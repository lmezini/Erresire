import numpy as np
from shapely.geometry import Polygon
import warnings
from .create_lens_model import CreateLensModel


def get_caustic_area(ra, dec):
    """
    Compute the largest polygonal caustic area and its centroid.

    Given lists (or arrays) of RA and Dec coordinates representing one or
    more closed caustic curves, this function constructs a polygon for each
    curve and computes its area. Self-intersecting polygons are automatically
    corrected via ``buffer(0)``. The function returns the area of the largest
    valid caustic polygon and the centroid of that polygon.

    Parameters
    ----------
    ra : array-like
        A sequence of arrays, where each inner array contains the right ascension
        coordinates of a caustic curve. Each element ``ra[j]`` should contain the
        full ordered set of RA points for polygon *j*.
    dec : array-like
        A sequence of arrays matching ``ra``, where ``dec[j]`` contains the
        corresponding declination coordinates for polygon *j*.

    Returns
    -------
    area : float
        The area of the largest valid caustic polygon.
    centroid : tuple of float
        The (RA, Dec) coordinates of the centroid of the largest polygon.

    Notes
    -----
    - Each ``ra[j]`` and ``dec[j]`` must have the same shape and represent an
      ordered boundary of a closed polygon.
    - If a polygon is self-intersecting, it is repaired using
      ``Polygon(...).buffer(0)``.
    - The centroid returned corresponds to the polygon with the maximum area.
    - Input coordinates are assumed to be in consistent units (typically arcseconds).

    """

    area = 0.0
    centroid = None
    for j in range(len(ra)):
        # Build polygon from the j-th contour
        points = np.array((ra[j], dec[j])).T
        if len(points) < 3:
            # Need at least 3 points to form a polygon
            continue

        poly = Polygon(points)

        # Fix self-intersections if any
        if not poly.is_valid:
            poly = poly.buffer(0)

        # buffer(0) can return a MultiPolygon; handle that
        if poly.is_empty:
            continue
        if poly.geom_type == 'MultiPolygon':
            # Pick the largest sub-polygon
            poly = max(poly.geoms, key=lambda p: p.area)

        area_j = poly.area

        # Keep the largest caustic seen so far
        if area_j > area:
            area = area_j
            centroid = poly.centroid.coords[0]

    return area, centroid


def get_galaxy_coordinates(lens_distance_ang_diam):
    """
    Draw a random galaxy position in the lens plane near the halo center.

    The azimuthal angle is uniform. The radius is drawn from a Maxwellian-like
    distribution, :math:`p(r) \propto r^2 \exp(-r^2 / (2\sigma^2))` with
    :math:`\sigma = 192` pc, sampled on a grid of 2000 points between 0 and
    1000 pc. The radius is converted to an angular offset using the angular
    diameter distance to the lens.

    Parameters
    ----------
    lens_distance_ang_diam : float
        Angular diameter distance to the lens in Mpc.

    Returns
    -------
    x : float
        Galaxy x-offset from the halo center in arcsec.
    y : float
        Galaxy y-offset from the halo center in arcsec.
    """

    phi = np.random.uniform(0, 2*np.pi)

    # Radii in pc
    radii_pc = np.linspace(0, 1000, 2000)
    sigma = 192.0

    # Maxwellian-like PDF: r^2 exp(-r^2 / (2 sigma^2))
    pdf = radii_pc**2 * np.exp(-radii_pc**2 / (2*sigma**2))
    pdf /= pdf.sum()  # normalize

    # Sample a radius (pc)
    r_pc = np.random.choice(radii_pc, p=pdf)

    # Convert pc to Mpc
    r_mpc = r_pc / 1e6

    # Convert to radians using angular-diameter distance
    theta_rad = r_mpc / lens_distance_ang_diam

    # Convert radians to arcsec
    r_arcsec = theta_rad * 206265.0

    x = r_arcsec * np.cos(phi)
    y = r_arcsec * np.sin(phi)

    return x, y
