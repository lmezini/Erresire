import numpy as np
from lenstronomy.Cosmo import nfw_param


class CreateLensModel:
    def __init__(self):
        """
        Create kwargs used as input for lenstronomy for each lens component
        """

    @staticmethod
    def nfw_ellipse_create_kwargs(LC, properties, x, y, lens_geo_params, cosmo=None):
        """
        Create all necessary arguments needed as input for lenstronomy halos
        Need Rs and alpha Rs in arcsecs!

        Args:
            LC (object): lens cosmo (from lenstronomy)
            properties (pandas dataframe): dataframe with lens halo properties

        Returns:
            list: list containing dictionary of args to be used as input for lenstronomy
        """

        normalization = properties['rho'].values[0]*1e9
        rs = properties['rs'].values[0]*1e-3
        c = nfw_param.NFWParam(cosmo=cosmo).c_rho0(
            normalization, lens_geo_params['z_lens'])
        m200 = nfw_param.NFWParam(cosmo=cosmo).M200(rs, normalization, c)

        Rs_angle, alpha_Rs = LC.nfw_physical2angle(M=m200, c=c)

        # ellipticity parameters used by lenstronomy for elliptical NFW
        e1 = properties['e1'].values[0]
        e2 = properties['e2'].values[0]

        # create kwargs
        halo_kwargs = {
            "Rs": Rs_angle,
            "alpha_Rs": alpha_Rs,
            "e1": e1,
            "e2": e2,
            "center_x": x,
            "center_y": y
        }

        return halo_kwargs

    @staticmethod
    def sersic_ellipse_sphere_create_kwargs(
        properties,
        LC,
        x=0.0,
        y=0.0,
        cosmo=None
    ):
        """
        Create kwarg dictionary for lenstronomy lensmodel
        sersic mass profile

        Args:
            properties (pandas dataframe):
            LC (object): lens cosmo from lenstronomy
            x,y (float): galaxy coordinates

        Returns:
            dict: kwargs for lenstronomy lensmodel
        """

        R_sersic_ang = properties['sphere_half_light_radius_arcsec'].values[0]

        k_eff = LC.sersic_m_star2k_eff(
            m_star=properties['sphere_mass_stellar'].values[0], R_sersic=R_sersic_ang, n_sersic=properties['sphere_sersic_index'].values[0]
        )
        position_angle = properties['position_angle'].values[0]
        q = properties['sphere_axis_ratio'].values[0]
        e_mag = (1 - q**2) / (1 + q**2)
        # Assemble (e1, e2)
        e1 = e_mag * np.cos(2 * position_angle)
        e2 = e_mag * np.sin(2 * position_angle)

        kwargs = {
            "k_eff": k_eff,
            "R_sersic": R_sersic_ang,
            "n_sersic": properties['sphere_sersic_index'].values[0],
            "center_x": x,
            "center_y": y,
            "e1": e1,
            "e2": e2,
        }

        return kwargs

    @staticmethod
    def sersic_ellipse_disk_create_kwargs(
        properties,
        LC,
        x=0.0,
        y=0.0,
        cosmo=None
    ):
        """
        Create kwarg dictionary for lenstronomy lensmodel
        sersic mass profile

        Args:
            properties (pandas dataframe):
            LC (object): lens cosmo from lenstronomy
            x,y (float): galaxy coordinates

        Returns:
            dict: kwargs for lenstronomy lensmodel
        """

        R_sersic_ang = properties['disk_half_light_radius_arcsec'].values[0]

        k_eff = LC.sersic_m_star2k_eff(
            m_star=properties['disk_mass_stellar'].values[0],
            R_sersic=R_sersic_ang, n_sersic=properties['disk_sersic_index'].values[0]
        )
        position_angle = properties['position_angle'].values[0]
        q = properties['disk_axis_ratio'].values[0]
        e_mag = (1 - q**2) / (1 + q**2)
        # Assemble (e1, e2)
        e1 = e_mag * np.cos(2 * position_angle)
        e2 = e_mag * np.sin(2 * position_angle)

        kwargs = {
            "k_eff": k_eff,
            "R_sersic": R_sersic_ang,
            "n_sersic": properties['disk_sersic_index'].values[0],
            "center_x": x,
            "center_y": y,
            "e1": e1,
            "e2": e2,
        }

        return kwargs
