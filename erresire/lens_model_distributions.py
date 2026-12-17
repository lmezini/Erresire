import numpy as np
from scipy.stats import norm
from colossus.lss import mass_function


def get_source_position_in_caustic(caustic_r, center_x, center_y):
    """
    Get 2D angular coordinates of source in the plane of lens, uniformly over the circular caustic.

    Args:
        caustic_r (float): maximum extent of the caustics (angular unit)
        center_x (float): x-coordinate of caustic center
        center_y (float): y-coordinate of caustic center

    Returns:
        float: RA coordinate
        float: DEC coordinate
    """
    phi_val = np.random.uniform(0, 2 * np.pi)  # azimuthal angle
    # radial distance, sqrt ensures uniform area
    r_val = np.sqrt(np.random.uniform()) * caustic_r

    RA = center_x + r_val * np.cos(phi_val)
    DEC = center_y + r_val * np.sin(phi_val)

    return RA, DEC


def get_shear():
    """
    return gamma1 and gamma2 arguments for lenstronomy shear

    Returns:
        float: gamma1
        float: gamma2
    """

    x = np.linspace(-0.16, 0.16, 1000)
    shear_pdf = norm.pdf(x, 0.0, 0.05)

    gamma1s = np.random.choice(x, p=shear_pdf / np.sum(shear_pdf))
    gamma2s = np.random.choice(x, p=shear_pdf / np.sum(shear_pdf))

    return gamma1s, gamma2s


def compute_hmf_weights(
    catalog,
    cosmo,
    mass_key='mass',
    z_min=0.0,
    z_max=4.0,
    num_mass_bins=40,
    num_z_bins=30,
    mass_definition='200c',
    hmf_model='tinker08'
):
    """
    Calculate weights to correct an existing catalog's mass
    distribution to match the theoretical HMF integrated over
    a redshift range.

    The catalog does not need redshift information.

    Assumptions:
        - Catalog masses are in physical Msun.
        - The catalog mass definition matches mass_definition.
        - Catalog objects represent distinct halos.

    Returns:
        weights: normalized weight for each catalog object.
        mass_edges: mass-bin edges.
        correction_factors: correction factor per mass bin.
        hmf_integrated: theoretical counts integrated over redshift.
        counts_catalog: raw catalog counts per mass bin.
    """

    # Check catalog for possible issues
    if catalog.empty:
        raise ValueError("Catalog is empty.")

    masses_catalog = catalog[mass_key].to_numpy(dtype=float)

    if not np.all(np.isfinite(masses_catalog)):
        raise ValueError("Catalog contains non-finite masses.")

    if np.any(masses_catalog <= 0):
        raise ValueError("All catalog masses must be positive.")

    from colossus.cosmology import cosmology

    cosmo_colossus = cosmology.setCosmology(
        'lens_pop_cosmo',
        params=dict(
            flat=True,
            H0=cosmo.H0.value,
            Om0=cosmo.Om0,
            Ob0=cosmo.Ob0,
            # sigma8=sigma8,
            # ns=ns,
            # relspecies=False,   # astropy cosmo has Tcmb0=0; check your Colossus version accepts this
        ),
    )

    # Define mass bins
    mass_edges = np.logspace(
        np.log10(masses_catalog.min()),
        np.log10(masses_catalog.max()),
        num_mass_bins + 1
    )

    mass_centers = np.sqrt(mass_edges[:-1] * mass_edges[1:])
    delta_lnM = np.diff(np.log(mass_edges))

    # Convert physical Msun to Msun/h for Colossus
    h = cosmo_colossus.h
    masses_colossus = mass_centers * h

    # Define redshift shells
    z_edges = np.linspace(z_min, z_max, num_z_bins + 1)

    z_centers = 0.5 * (z_edges[:-1] + z_edges[1:])

    # Full-sky comoving volume in comoving Mpc^3 (matches the comoving
    # number density from Colossus dndlnM after the h^3 conversion below)
    volumes = cosmo.comoving_volume(z_edges).value

    # Volume of each redshift shell
    dV = np.diff(volumes)

    # Integrate theoretical HMF over redshift
    hmf_integrated = np.zeros(num_mass_bins, dtype=float)

    for i, z in enumerate(z_centers):

        mf = mass_function.massFunction(
            masses_colossus,
            z,
            mdef=mass_definition,
            model=hmf_model,
            q_out='dndlnM'
        )

        # Convert (Mpc/h)^-3 to physical Mpc^-3
        mf *= h**3

        # Integrate over mass and comoving volume
        hmf_integrated += mf * delta_lnM * dV[i]

    # Calculate catalog mass distribution
    counts_catalog, _ = np.histogram(
        masses_catalog,
        bins=mass_edges
    )

    # Normalize theoretical distribution
    if hmf_integrated.sum() <= 0:
        raise ValueError("Integrated HMF is zero.")

    hmf_scaled = (
        hmf_integrated
        * counts_catalog.sum()
        / hmf_integrated.sum()
    )

    # Calculate correction factors
    correction_factors = np.zeros(num_mass_bins, dtype=float)

    populated = counts_catalog > 0

    correction_factors[populated] = (
        hmf_scaled[populated] / counts_catalog[populated]
    )

    # Assign weights to catalog objects
    mass_indices = np.digitize(
        masses_catalog,
        mass_edges
    ) - 1

    mass_indices = np.clip(
        mass_indices,
        0,
        num_mass_bins - 1
    )

    weights = correction_factors[mass_indices]

    if weights.sum() <= 0:
        raise ValueError("All correction weights are zero.")

    weights /= weights.sum()

    return (
        weights,
        mass_edges,
        correction_factors,
        hmf_integrated,
        counts_catalog
    )


def select_random_object(catalog,
                         z_bin_range=None,
                         mass_range=None,
                         mass_key='mass',
                         redshift_key='redshift',
                         mass_function_weights=None):
    """
    Select a random object from a catalog with optional redshift and mass filtering.

    This function samples a single object from a catalog of galaxies or halos. 
    Optional redshift and mass ranges can be applied to restrict the selection. 
    Additionally, for halo catalogs, objects can be weighted according to the halo 
    mass function when ``mass_function_scale=True`` to account for the expected 
    number density of halos of different masses.

    The galaxy-hosting halo mass and halo catalog mass must be linear masses
    expressed in the same units and use compatible mass definitions for
    the matching to be meaningful. The selected halo mass is required to
    lie within ±0.01 dex of the galaxy-hosting halo mass.

    Parameters
    ----------
    catalog : pandas.DataFrame
        Catalog of galaxies or halos. Must include columns specified by ``mass_key`` 
        and ``redshift_key``.
    z_bin_range : list of two floats, optional
        Redshift range [z_min, z_max] for selection. If None, no redshift filtering is applied.
    mass_range : list of two floats, optional
        Mass range [mass_min, mass_max] for selection. If None, no mass filtering is applied.
    mass_key : str, default 'mass'
        Column name representing object mass.
    redshift_key : str, default 'redshift'
        Column name representing object redshift.
    mass_function_weights : np.ndarray, optional
        Array of precomputed weights (same length as catalog). If None, uniform sampling.

    Returns
    -------
    catalog_object : pandas.DataFrame
        A single-row DataFrame containing the properties of the selected object. 
        Returns an empty DataFrame if no objects match the filtering criteria.

    """

    # Apply redshift filtering
    if z_bin_range is not None:
        catalog = catalog[
            (catalog[redshift_key] >= z_bin_range[0]) &
            (catalog[redshift_key] < z_bin_range[1])
        ]
    # Raise error if no objects remain
    if catalog.empty:
        raise ValueError(
            "No objects found in catalog after applying redshift/mass filters."
        )

    # Apply mass filtering
    if mass_range is not None:
        catalog = catalog[
            (catalog[mass_key] >= mass_range[0]) &
            (catalog[mass_key] < mass_range[1])
        ]

    # Raise error if no objects remain
    if catalog.empty:
        raise ValueError(
            "No objects found in catalog after applying redshift/mass filters."
        )

    # Mass-function-weighted selection
    # Sample using weights if provided
    if mass_function_weights is not None:
        # Filter weights to match filtered catalog
        filtered_weights = mass_function_weights[catalog.index]
        filtered_weights /= filtered_weights.sum()  # normalize
        selected_idx = np.random.choice(catalog.index, p=filtered_weights)

        return catalog.loc[[selected_idx]].copy()

    return catalog.sample(n=1).copy()
