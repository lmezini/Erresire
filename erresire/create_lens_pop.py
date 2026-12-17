import numpy as np
import pandas as pd

from . import lens_model_distributions as LensModelDistributions
from . import lens_model_extra_methods as LensModelExtraMethods
from .create_lens_model import CreateLensModel
from lenstronomy.LensModel.lens_model import LensModel

from lenstronomy.Cosmo.lens_cosmo import LensCosmo

from lenstronomy.LensModel.lens_model_extensions import LensModelExtensions
from lenstronomy.LensModel.Solver.lens_equation_solver import LensEquationSolver


class CreateLensPop():
    """
    Create a population of lenses via Monte Carlo sampling and ray tracing.

    Parameters
    ----------
    cosmo : astropy.cosmology.Cosmology
        Cosmology used by ``LensCosmo`` for all distance calculations. It should
        match the cosmology hard-coded in ``CreateLensModel`` and
        ``LensModelDistributions``.
    halo_catalog : pandas.DataFrame
        Dark matter halo catalog. Columns used here: the halo mass column.
    lens_catalog : pandas.DataFrame
        Galaxy catalog with redshifts. Required even if no galaxy component is
        modelled, because the lens redshift and host halo mass come from it.
    source_catalog : pandas.DataFrame
        Source catalog.
    halo_type : list of str or None
        lenstronomy lens model name for each halo component, e.g. the elliptical
        NFW model matching the kwargs built by ``nfw_ellipse_create_kwargs``.
        ``None`` disables the halo component in the lens model.
    galaxy_type : list of str or None
        lenstronomy lens model name for each galaxy component, e.g. one Sersic
        model name per component. Check the names against your installed
        lenstronomy version (recent versions use e.g.``SERSIC_ELLIPSE_POTENTIAL``
        rather than ``SERSIC_ELLIPSE``).
        ``None`` disables the galaxy component.
    galaxy_function : list of str
        Prefix of the ``CreateLensModel`` static method that builds kwargs for
        each entry of ``galaxy_type``. The method called is
        ``CreateLensModel.<name>_create_kwargs``. Example:
        ``["sersic_ellipse_sphere", "sersic_ellipse_disk"]``. Must have the same
        length as ``galaxy_type``.
    halo_function : list of str
        Same as ``galaxy_function`` but for halos, e.g. ``["nfw_ellipse"]``.
        Must have the same length as ``halo_type``.
    shear : bool, optional
        Whether to add external shear drawn by
        ``LensModelDistributions.get_shear``. Default True.
    mass_function_weights : numpy.ndarray, optional
        Per-object sampling weights for ``lens_catalog``, e.g. from
        ``LensModelDistributions.compute_hmf_weights`` computed on
        ``lens_catalog`` using the same mass column as ``gal_halo_mass_key``.
        Weights are looked up by index label, so ``lens_catalog`` must have a
        default ``RangeIndex``. If None, lenses are sampled uniformly and will reflect
        underlying distribution of input catalog.


    """

    def __init__(self, cosmo, halo_catalog, lens_catalog, source_catalog,
                 halo_type, galaxy_type, galaxy_function, halo_function,
                 shear=True, mass_function_weights=None):

        self.cosmo = cosmo
        self.halo_type = halo_type
        self.galaxy_type = galaxy_type
        self.shear = shear
        self.halo_catalog = halo_catalog
        self.lens_catalog = lens_catalog
        self.source_catalog = source_catalog
        self.galaxy_function = galaxy_function
        self.halo_function = halo_function
        self.mass_function_weights = mass_function_weights

    def create_galaxy_halo_pair(self, z_lens_min, z_lens_max, gal_halo_mass_min=None,
                                gal_halo_mass_max=None, gal_halo_mass_key='h_mass',
                                halo_mass_key='m_intrinsic'):
        """
        Create galaxy–halo pair to construct lens.

        This function selects a lens galaxy from the lens catalog within a specified
        redshift interval and then selects a corresponding dark matter halo whose
        mass closely matches the halo mass of the chosen galaxy.

        Parameters
        ----------
        z_lens_min : float
            Minimum redshift of the lens galaxy selection bin.
        z_lens_max : float
            Maximum redshift of the lens galaxy selection bin.


        Returns
        -------
        halo_cat_object : pandas.DataFrame
            A single-row DataFrame containing the properties of the selected halo.
        lens_cat_object : pandas.DataFrame
            A single-row DataFrame containing the properties of the selected
            lens galaxy.

        Notes
        -----
        - The halo is selected such that its mass ``halo_mass`` lies within ±0.01 dex
        of the galaxy's halo mass.
        """

        mass_range = None
        if gal_halo_mass_min is not None or gal_halo_mass_max is not None:
            lower = (
                gal_halo_mass_min
                if gal_halo_mass_min is not None
                else self.lens_catalog[gal_halo_mass_key].min()
            )
            upper = (
                gal_halo_mass_max
                if gal_halo_mass_max is not None
                else self.lens_catalog[gal_halo_mass_key].max()
            )
            mass_range = [lower, upper]

        lens_cat_object = LensModelDistributions.select_random_object(
            self.lens_catalog,
            z_bin_range=[z_lens_min, z_lens_max],
            mass_range=mass_range,
            mass_key=gal_halo_mass_key,
            mass_function_weights=self.mass_function_weights
        )

        gal_halo_mass = np.log10(lens_cat_object[gal_halo_mass_key].values[0])

        halo_cat_object = LensModelDistributions.select_random_object(
            self.halo_catalog,
            mass_key=halo_mass_key,
            mass_range=[
                10**(gal_halo_mass - 0.01),
                10**(gal_halo_mass + 0.01)
            ]
        )

        return halo_cat_object, lens_cat_object

    def create_lens_source_pair(self, lens_cat_object, z_bin_min, z_bin_max):
        """
        Given a lens object and a redshift range, randomly select a source galaxy 
        and compute the geometric and cosmological properties of the lens-source system.

        This method selects a source from the source catalog within the specified redshift bin,
        constructs a `LensCosmo` object to compute cosmological distances, and stores 
        relevant lensing geometry parameters.

        Parameters
        ----------
        lens_cat_object : pandas.DataFrame
            Single-row DataFrame representing the lens galaxy, typically from the lens catalog.
            Must include a `redshift` column.
        z_bin_min : float
            Lower bound of the source redshift bin.
        z_bin_max : float
            Upper bound of the source redshift bin.

        Returns
        -------
        LC : LensCosmo
            Cosmology object initialized for the lens-source pair.
        lens_geo_params : dict
            Dictionary containing geometric and distance properties of the lens-source system:
            - `z_lens` : redshift of the lens
            - `z_source` : redshift of the source
            - `source_dist` : comoving distance to the source (Mpc)
            - `lens_dist` : comoving distance to the lens (Mpc)
            - `lens_source_dist` : comoving distance between lens and source (Mpc)
            - `area_at_source` : surface area of a sphere at the source distance (Mpc²)
        source_cat_object : pandas.DataFrame
            Single-row DataFrame of the selected source galaxy.

        Notes
        -----
        - The method uses `select_random_object` from the source catalog to sample the source redshift.
        - `LensCosmo` is used to compute cosmological distances and lensing geometry.
        - `area_at_source` is computed as the surface area of a sphere at the source's comoving distance.
        """

        lens_geo_params = {}

        z_lens = lens_cat_object['redshift'].values[0]

        lens_geo_params['z_lens'] = z_lens

        # using galaxy catalog, select redshift within bounds of bin for source
        source_cat_object = LensModelDistributions.select_random_object(
            self.source_catalog,
            z_bin_range=[z_bin_min, z_bin_max],
        )

        z_source = source_cat_object['redshift'].values[0]
        lens_geo_params['z_source'] = z_source

        # actual lens cosmo for lens and source
        LC = LensCosmo(
            z_lens=z_lens, z_source=z_source, cosmo=self.cosmo)

        # calculate physical distances to lens and source (comoving)
        source_dist = LC.ds*(1+z_source)  # in units of MPc
        lens_dist = LC.dd*(1+z_lens)  # in units of MPc
        # from https://arxiv.org/html/2401.04165v1
        lens_source_dist = LC.dds*(1+z_source)  # in units of MPc

        lens_geo_params['source_dist'] = source_dist
        lens_geo_params['lens_dist'] = lens_dist
        lens_geo_params['lens_source_dist'] = lens_source_dist

        lens_geo_params['area_at_source'] = 4*np.pi*source_dist**2

        return LC, lens_geo_params, source_cat_object

    def get_all_kwargs(self, LC, lens_geo_params, lens_cat_object,
                       halo_cat_object):
        """
        Gather all keyword arguments required for lenstronomy and construct the lens model.

        This method generates the complete set of keyword arguments (`kwargs_lens`) 
        for the lensing components (shear, galaxy, halo) defined in the instance. 
        It also constructs a `LensModel` object with the specified lens components, and
        cosmological distances.

        Parameters
        ----------
        LC : LensCosmo
            LensCosmo object containing cosmological distances for the lens-source system.
        lens_geo_params : dict
            Dictionary with geometric parameters of the lensing system, including:
            - `z_lens`: lens redshift
            - `z_source`: source redshift
            - `lens_dist`, `source_dist`, `lens_source_dist`, etc.
        lens_cat_object : pandas.DataFrame
            Single-row DataFrame of the selected lens galaxy properties.
        halo_cat_object : pandas.DataFrame
            Single-row DataFrame of the selected halo properties.


        Returns
        -------
        kwargs_lens : list of dict
            List of dictionaries containing keyword arguments for each lens component 
            (shear, galaxy, halo) compatible with lenstronomy.
        lens_model : LensModel
            lenstronomy `LensModel` object constructed from the lens components and their 
            associated cosmological distances.

        """

        # empty list for all lens keywords
        kwargs_lens = []
        lens_model_list = []

        # if including shear, create kwargs
        if self.shear:

            lens_model_list.append("SHEAR")
            # get gammas for shear
            gamma1, gamma2 = LensModelDistributions.get_shear()
            shear_kwargs = {"gamma1": gamma1, "gamma2": gamma2}

            kwargs_lens.append(shear_kwargs)

        # 2. GALAXY COMPONENTS
        # make sure galaxy function exists for each type in inputs
        if self.galaxy_type is not None:
            if len(self.galaxy_type) != len(self.galaxy_function):
                raise ValueError(
                    "galaxy_type and galaxy_function must have the same length."
                )

        if self.galaxy_type is not None:
            # get galaxy coordinates
            x_coord, y_coord = LensModelExtraMethods.get_galaxy_coordinates(
                LC.dd)
            for i, gtype in enumerate(self.galaxy_type):
                lens_model_list.append(gtype)

                gfunc_name = self.galaxy_function[i]
                fn = getattr(
                    CreateLensModel,
                    gfunc_name + "_create_kwargs"
                )

                # Build kwargs
                galaxy_kwargs = fn(
                    LC=LC,
                    properties=lens_cat_object,
                    x=x_coord,
                    y=y_coord,
                )

                # Each component yields one kwargs dict, append it
                kwargs_lens.append(galaxy_kwargs)

        # 3. HALO COMPONENTS
        # make sure halo function is defined for each type in inputs
        if self.halo_type is not None:
            if len(self.halo_type) != len(self.halo_function):
                raise ValueError(
                    "halo_type and halo_function must have the same length."
                )

        if self.halo_type is not None:
            for i, htype in enumerate(self.halo_type):
                lens_model_list.append(htype)

                hfunc_name = self.halo_function[i]
                fn = getattr(
                    CreateLensModel,
                    hfunc_name + "_create_kwargs"
                )

                # Build kwargs
                halo_kwargs = fn(
                    LC=LC,
                    properties=halo_cat_object,
                    x=0.0,
                    y=0.0,
                    lens_geo_params=lens_geo_params,
                    cosmo=self.cosmo
                )

                kwargs_lens.append(halo_kwargs)

        lens_model = LensModel(lens_model_list,
                               z_lens=lens_geo_params['z_lens'],
                               z_source=lens_geo_params['z_source'])

        return kwargs_lens, lens_model

    def compute_lens_weights(self, mass_key='h_mass', **kwargs):
        """
        Compute HMF sampling weights for the lens catalog using self.cosmo and
        store them in self.mass_function_weights.

        kwargs are passed to LensModelDistributions.compute_hmf_weights
        (sigma8, ns, mass_definition, z_min, z_max, ...).

        """
        weights, *diagnostics = LensModelDistributions.compute_hmf_weights(
            self.lens_catalog, self.cosmo, mass_key=mass_key, **kwargs
        )
        self.mass_function_weights = weights

        return diagnostics

    def ray_trace(self, kwargs_lens, lens_model):
        """Perform ray tracing to find lensed image positions for a randomly
        placed source.

        Computes the critical curves and caustics of the lens model, places a
        source inside a region centered on centroid of caustics, and solves the lens
        equation for the resulting image positions and magnifications.

        Args:
            kwargs_lens (list[dict]): Lens model keyword arguments, one dict per
                lens component, in the format expected by `lens_model`.
            lens_model (lenstronomy.LensModel.lens_model.LensModel): Lens model
                used to build the lens equation solver, compute critical curves
                and caustics, and evaluate magnifications.

        Returns:
            tuple: A 7-tuple ``(RA, DEC, theta_ra, theta_dec, mags, r, caustic_area)``:

            - RA (float): Source x-position (RA) in arcsec.
            - DEC (float): Source y-position (Dec) in arcsec.
            - theta_ra (np.ndarray): RA coordinates of the images in the lens
            plane, in arcsec (up to 6 images).
            - theta_dec (np.ndarray): Dec coordinates of the images in the lens
            plane, in arcsec (up to 6 images).
            - mags (np.ndarray): Magnification of each image; negative values
            indicate flipped parity.
            - r (float): Radius in arcsec of the region around the caustic
            centroid used to place the source (fixed at 3.25).
            - caustic_area (float): Area enclosed by the caustic curves
            (arcsec^2).

        Notes:
            If the routine cannot find caustics, the source position is returned as NaN, the image and
            magnification arrays are empty lists, and `r` and `caustic_area` are
            0.0.
        """

        solver = LensEquationSolver(lens_model)
        lensModelExt = LensModelExtensions(lens_model)

        # calculate caustic and critical curves
        ra_crit_list, dec_crit_list, ra_caustic_list, dec_caustic_list = (
            lensModelExt.critical_curve_caustics(
                kwargs_lens,
                center_x=0,
                center_y=0
            )
        )

        # Default outputs
        RA = np.nan
        DEC = np.nan
        theta_ra = []
        theta_dec = []
        mags = []
        r = 0.0
        caustic_area = 0.0

        # if caustics are found, calculate area of region to be used as proxy for cross section
        if len(ra_caustic_list) > 0:

            caustic_area, centroid = LensModelExtraMethods.get_caustic_area(
                ra_caustic_list,
                dec_caustic_list
            )

            if centroid is not None:
                center_x, center_y = centroid
                r = 3.25

                # place source in circle of radius r with center at centroid
                RA, DEC = LensModelDistributions.get_source_position_in_caustic(
                    r,
                    center_x=center_x,
                    center_y=center_y
                )

                # solve lens equation
                theta_ra, theta_dec = solver.findBrightImage(
                    RA,
                    DEC,
                    kwargs_lens,
                    numImages=6,
                    arrival_time_sort=False,
                    verbose=False
                )

                # get image magnifications if there are any
                mags = lens_model.magnification(
                    theta_ra,
                    theta_dec,
                    kwargs_lens
                )

        return RA, DEC, theta_ra, theta_dec, mags, r, caustic_area

    def monte_carlo(self, z_lens_min, z_lens_max, z_source_min=None,
                    z_source_max=None, gal_halo_mass_min=None, gal_halo_mass_max=None,
                    gal_halo_mass_key='h_mass',
                    halo_mass_key='m_intrinsic'):
        """
        Construct lens by randomly selecting different halo/galaxy/shear properties.
        Select random sources and perform ray tracing.

        Build one lens and ray trace several random sources through it.

        A galaxy-halo pair is selected once (up to 10 attempts). The galaxy's
        position angle is set to the halo's position angle plus a Gaussian
        offset (sigma = 10 degrees). Then ``n = 5`` realizations are generated;
        in each, a new source is drawn and a new shear and galaxy offset from
        the halo center are sampled, and the lens equation is solved. As a result
        all rows share the same galaxy, halo, lens redshift, and galaxy position
        angle. Shear, galaxy position offset, and the source differ between
        rows, so rows are not independent draws of the lens population.

        Parameters
        ----------
        z_lens_min, z_lens_max : float
            Redshift range for selecting the lens galaxy.
        z_source_min : float, optional
            Minimum source redshift. Defaults to ``z_lens + 0.05``. If a smaller
            value is given, it is raised to ``z_lens + 0.05`` and a warning is
            printed.
        z_source_max : float, optional
            Maximum source redshift. Defaults to 10.0.
        gal_halo_mass_min, gal_halo_mass_max : float, optional
            Linear host-halo mass limits (same units as ``gal_halo_mass_key``)
            applied to lens galaxy selection. No limit if not given.
        gal_halo_mass_key : str, optional
            Lens catalog column holding the host halo mass. Default ``'h_mass'``.
        halo_mass_key : str, optional
            Halo catalog column matched to the galaxy host mass (within
            +/-0.01 dex). Default ``'m_intrinsic'``.

        Returns
        -------
        df_all : pandas.DataFrame
            One row per source realization (5 rows). Columns include image count,
            source id and position, redshifts, distances, caustic area, the
            source-placement radius, up to 6 image magnifications and
            positions, catalog ids (halo and/or galaxy if enabled), and all
            lens model kwargs (shear, galaxy, halo). Kwarg names shared by
            several components are suffixed with a counter (e.g. ``e1_1``,
            ``e1_2``).


        """

        df_all = pd.DataFrame()

        # Try to create galaxy-halo pair based on halo mass
        # Try 10 times, exit if match not found
        # If match not found, galaxy and halo catalogs might not have good overlap
        max_attempts = 10
        matched = False
        for attempt in range(max_attempts):
            try:
                halo_cat_object, lens_cat_object = self.create_galaxy_halo_pair(
                    z_lens_min=z_lens_min,
                    z_lens_max=z_lens_max,
                    gal_halo_mass_min=gal_halo_mass_min,
                    gal_halo_mass_max=gal_halo_mass_max,
                    gal_halo_mass_key=gal_halo_mass_key,
                    halo_mass_key=halo_mass_key
                )
                matched = True
                break

            except ValueError as e:
                if attempt == max_attempts - 1:
                    raise RuntimeError(
                        f"Unable to find a matching galaxy-halo pair "
                        f"after {max_attempts} attempts."
                    ) from e

        if not matched:
            raise RuntimeError("Unable to match galaxy to halo.")

        # get galaxy ellipticity components such that it
        # is rotationally offset from host halo by some angle

        # select galaxy angle offset from halo
        mu, sigma = 0, 10  # mean and standard deviation
        s = np.random.normal(mu, sigma, 1)

        # position angle of halo from ellipticities
        # in radians
        phi_old = 0.5 * \
            np.arctan2(halo_cat_object['e2'].values[0],
                       halo_cat_object['e1'].values[0])

        # New position angle
        phi_new = phi_old + s*np.pi/180

        # galaxy position angle is halo position angle + offset
        lens_cat_object['position_angle'] = phi_new[0]
        z_lens = lens_cat_object['redshift'].values[0]

        # Set default source redshift limits if not provided
        if z_source_min is None:
            z_source_min = z_lens + 0.05

        if z_source_max is None:
            z_source_max = 10.0

        # Ensure minimum source redshift is sufficiently behind the lens
        if z_source_min <= z_lens + 0.05:
            print(
                f"WARNING: z_source_min ({z_source_min:.3f}) is too small "
                f"for the selected lens redshift (z_lens={z_lens:.3f}). "
                f"Adjusting z_source_min to {z_lens + 0.05:.3f}."
            )
            z_source_min = z_lens + 0.05

        # Check that the source redshift interval is valid
        if z_source_min >= z_source_max:
            raise ValueError(
                f"Invalid source redshift range: "
                f"z_source_min={z_source_min:.3f}, "
                f"z_source_max={z_source_max:.3f}."
            )

        for i in range(5):

            LC, lens_geo_params, source_cat_object = self.create_lens_source_pair(
                lens_cat_object,
                z_source_min,
                z_source_max
            )

            kwargs_lens, lens_model = self.get_all_kwargs(
                LC,
                lens_geo_params=lens_geo_params,
                lens_cat_object=lens_cat_object,
                halo_cat_object=halo_cat_object,
            )

            RA, DEC, theta_ra, theta_dec, mags, r, caustic_area = self.ray_trace(
                kwargs_lens,
                lens_model,
            )

            df = pd.DataFrame(
                {
                    "n_img": len(theta_ra),
                    "s_id": int(source_cat_object["id"].values[0]),
                    "source_DEC": DEC,
                    "source_RA": RA,
                    "z_lens": lens_geo_params["z_lens"],
                    "z_source": lens_geo_params["z_source"],
                    "caustic_radius": r,
                    "source_dist": lens_geo_params['source_dist'],
                    "lens_source_dist": lens_geo_params['lens_source_dist'],
                    "caustic_area": caustic_area,
                    "mag_0": np.nan,
                    "mag_1": np.nan,
                    "mag_2": np.nan,
                    "mag_3": np.nan,
                    "mag_4": np.nan,
                    "mag_5": np.nan,
                    "theta_ra_0": np.nan,
                    "theta_ra_1": np.nan,
                    "theta_ra_2": np.nan,
                    "theta_ra_3": np.nan,
                    "theta_ra_4": np.nan,
                    "theta_ra_5": np.nan,
                    "theta_dec_0": np.nan,
                    "theta_dec_1": np.nan,
                    "theta_dec_2": np.nan,
                    "theta_dec_3": np.nan,
                    "theta_dec_4": np.nan,
                    "theta_dec_5": np.nan,
                },
                index=[0],
            )

            # If there is a halo, save id and projection data in dataframe
            if self.halo_type != None:
                df["h_id"] = int(halo_cat_object['h_id'].values[0])
                df["cat_id"] = int(halo_cat_object['cat_id'].values[0])
                df["projection_id"] = halo_cat_object["projection_id"].values[0]
                df["rot_angle"] = halo_cat_object["angle"].values[0]

            # If there is a galaxy, save galaxy id in dataframe too
            if self.galaxy_type != None:
                df["g_id"] = int(lens_cat_object["g_id"].values[0])

            # if there were images, update their magnifications in dataframe
            if len(mags) != 0:
                for j in range(len(mags)):
                    df["mag_{}".format(j)] = mags[j]
                    df["theta_ra_{}".format(j)] = theta_ra[j]
                    df["theta_dec_{}".format(j)] = theta_dec[j]

            # include lens model kwargs
            for kwarg in kwargs_lens:
                kwargs_df = pd.DataFrame([kwarg])
                df = pd.concat((df, kwargs_df), axis=1)
            df_all = pd.concat((df_all, df))

        # if lens has multiple components, some keys may be duplicated
        # rename duplicate keys
        s = df_all.columns.to_series().groupby(df_all.columns)
        df_all.columns = np.where(s.transform('size') > 1,
                                  df_all.columns + s.cumcount().add(1).astype(str),
                                  df_all.columns)

        return df_all.reset_index(drop=True)
