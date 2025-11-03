""" isometric latitude, meridian distance """

from __future__ import annotations

try:
    from numpy import array, broadcast_arrays
except ImportError:
    pass

from math import pi, tau

from .ellipsoid import Ellipsoid
from .mathfun import radians, degrees, cos, atan2, tan, sign
from . import rcurve
from . import rsphere
from .latitude import (
    geodetic2rectifying,
    rectifying2geodetic,
    geodetic2isometric,
    geodetic2authalic,
    authalic2geodetic,
)
from .utils import sph2cart, cart2sph

__all__ = [
    "loxodrome_inverse",
    "loxodrome_direct",
    "meridian_arc",
    "meridian_dist",
    "departure",
    "meanm",
]


COS_EPS = 1e-9


def meridian_dist(lat, ell: Ellipsoid = None, deg: bool = True) -> float:
    """
    Computes the ground distance on an ellipsoid from the equator to the input latitude.

    Parameters
    ----------
    lat : float
        geodetic latitude
    ell : Ellipsoid, optional
         reference ellipsoid (default WGS84)
    deg : bool, optional
         degrees input/output  (False: radians in/out)

    Results
    -------
    dist : float
         distance (meters)
    """
    return meridian_arc(0.0, lat, ell, deg)


def meridian_arc(lat1, lat2, ell: Ellipsoid = None, deg: bool = True) -> float:
    """
    Computes the ground distance on an ellipsoid between two latitudes.

    Parameters
    ----------
    lat1, lat2 : float
        geodetic latitudes
    ell : Ellipsoid, optional
         reference ellipsoid (default WGS84)
    deg : bool, optional
         degrees input/output  (False: radians in/out)

    Results
    -------
    dist : float
         distance (meters)
    """

    if deg:
        lat1, lat2 = radians(lat1), radians(lat2)

    rlat1 = geodetic2rectifying(lat1, ell, deg=False)
    rlat2 = geodetic2rectifying(lat2, ell, deg=False)

    return rsphere.rectifying(ell) * abs(rlat2 - rlat1)


def loxodrome_inverse(
    lat1,
    lon1,
    lat2,
    lon2,
    ell: Ellipsoid = None,
    deg: bool = True,
) -> tuple[float, float]:
    """
    computes the arc length and azimuth of the loxodrome
    between two points on the surface of the reference ellipsoid

    like Matlab distance('rh',...) and azimuth('rh',...)

    Parameters
    ----------

    lat1 : float
        geodetic latitude of first point
    lon1 : float
        geodetic longitude of first point
    lat2 : float
        geodetic latitude of second point
    lon2 : float
        geodetic longitude of second point
    ell : Ellipsoid, optional
         reference ellipsoid (default WGS84)
    deg : bool, optional
         degrees input/output  (False: radians in/out)

    Results
    -------

    lox_s : float
        distance along loxodrome (meters)
    az12 : float
        azimuth of loxodrome (degrees/radians)

    Based on Deakin, R.E., 2010, 'The Loxodrome on an Ellipsoid', Lecture Notes,
    School of Mathematical and Geospatial Sciences, RMIT University, January 2010

    [1] Bowring, B.R., 1985, 'The geometry of the loxodrome on the
    ellipsoid', The Canadian Surveyor, Vol. 39, No. 3, Autumn 1985,
    pp.223-230.
    [2] Snyder, J.P., 1987, Map Projections-A Working Manual. U.S.
    Geological Survey Professional Paper 1395. Washington, DC: U.S.
    Government Printing Office, pp.15-16 and pp. 44-45.
    [3] Thomas, P.D., 1952, Conformal Projections in Geodesy and
    Cartography, Special Publication No. 251, Coast and Geodetic
    Survey, U.S. Department of Commerce, Washington, DC: U.S.
    Government Printing Office, p. 66.
    """

    if deg:
        lat1, lon1, lat2, lon2 = radians(lat1), radians(lon1), radians(lat2), radians(lon2)

    try:
        lat1, lon1, lat2, lon2 = broadcast_arrays(lat1, lon1, lat2, lon2)

    except NameError:
        pass

    # compute changes in isometric latitude and longitude between points
    disolat = geodetic2isometric(lat2, deg=False, ell=ell) - geodetic2isometric(
        lat1, deg=False, ell=ell
    )
    dlon = lon2 - lon1

    # compute azimuth
    az12 = atan2(dlon, disolat)
    aux = abs(cos(az12))

    # compute distance along loxodromic curve
    dist = meridian_arc(lat2, lat1, deg=False, ell=ell) / aux

    # straight east or west
    i = aux < COS_EPS
    try:
        dist[i] = departure(lon2[i], lon1[i], lat1[i], ell, deg=False)
    except (AttributeError, TypeError):
        if i:
            dist = departure(lon2, lon1, lat1, ell, deg=False)

    if deg:
        az12 = degrees(az12) % 360.0

    try:
        return dist.squeeze()[()], az12.squeeze()[()]
    except AttributeError:
        return dist, az12


def loxodrome_direct(lat1, lon1, rng, a12, ell: Ellipsoid=None, deg: bool=True
    ) ->tuple:
    """
    Given starting lat, lon with arclength and azimuth, compute final lat, lon

    like Matlab reckon('rh', ...)
    except that "rng" in meters instead of "arclen" degrees of arc

    Parameters
    ----------
    lat1 : float
        inital geodetic latitude (degrees)
    lon1 : float
        initial geodetic longitude (degrees)
    rng : float
        ground distance (meters)
    a12 : float
        azimuth (degrees) clockwide from north.
    ell : Ellipsoid, optional
          reference ellipsoid
    deg : bool, optional
         degrees input/output  (False: radians in/out)

    Results
    -------
    lat2 : float
        final geodetic latitude (degrees)
    lon2 : float
        final geodetic longitude (degrees)
    """
    if deg:
        lat1_rad, lon1_rad, a12_rad = radians(lat1), radians(lon1), radians(a12)
    else:
        lat1_rad, lon1_rad, a12_rad = lat1, lon1, a12
    
    # Check if moving due east or west
    cos_az = abs(cos(a12_rad))
    
    if cos_az < COS_EPS:
        # Moving due east or west - use departure
        # For east/west movement, latitude doesn't change
        lat2_rad = lat1_rad
        
        # Calculate longitude change using departure formula
        parallel_radius = rcurve.parallel(lat1_rad, ell=ell, deg=False)
        dlon = rng / parallel_radius
        
        # Apply sign based on azimuth (east is positive, west is negative)
        if abs(a12_rad - pi/2) < abs(a12_rad - 3*pi/2):  # closer to 90° than 270°
            lon2_rad = lon1_rad + dlon
        else:
            lon2_rad = lon1_rad - dlon
    else:
        # General case - not due east/west
        # Calculate meridian arc distance
        meridian_dist = rng * cos_az
        
        # Find lat2 by iterating - we need to solve for lat2 such that
        # meridian_arc(lat1, lat2) = meridian_dist
        
        # Initial guess - use spherical approximation
        if ell is None:
            ell = Ellipsoid()
        
        # Use Newton's method to solve for lat2
        lat2_rad = lat1_rad + meridian_dist / rsphere.rectifying(ell)
        
        # Refine using meridian arc calculation
        for _ in range(10):  # Should converge quickly
            arc_dist = meridian_arc(lat1_rad, lat2_rad, ell, deg=False)
            if abs(arc_dist - abs(meridian_dist)) < 1e-12:
                break
            
            # Adjust lat2 - use sign to determine direction
            correction = (abs(meridian_dist) - arc_dist) / rsphere.rectifying(ell)
            if meridian_dist < 0:
                correction = -correction
            lat2_rad += correction
        
        # Calculate change in isometric latitude
        isolat1 = geodetic2isometric(lat1_rad, deg=False, ell=ell)
        isolat2 = geodetic2isometric(lat2_rad, deg=False, ell=ell)
        disolat = isolat2 - isolat1
        
        # Calculate longitude change
        dlon = disolat * tan(a12_rad)
        lon2_rad = lon1_rad + dlon
    
    # Convert back to degrees if needed
    if deg:
        lat2 = degrees(lat2_rad)
        lon2 = degrees(lon2_rad)
    else:
        lat2 = lat2_rad
        lon2 = lon2_rad
    
    return lat2, lon2


def departure(lon1, lon2, lat, ell: Ellipsoid = None, deg: bool = True) -> float:
    """
    Computes the distance along a specific parallel between two meridians.

    like Matlab departure()

    Parameters
    ----------
    lon1, lon2 : float
        geodetic longitudes (degrees)
    lat : float
        geodetic latitude (degrees)
    ell : Ellipsoid, optional
          reference ellipsoid
    deg : bool, optional
         degrees input/output  (False: radians in/out)

    Returns
    -------
    dist: float
        ground distance (meters)
    """
    if deg:
        lon1, lon2, lat = radians(lon1), radians(lon2), radians(lat)

    return rcurve.parallel(lat, ell=ell, deg=False) * (abs(lon2 - lon1) % pi)


def meanm(lat, lon, ell: Ellipsoid = None, deg: bool = True) -> tuple:
    """
    Computes geographic mean for geographic points on an ellipsoid

    like Matlab meanm()

    Parameters
    ----------
    lat : sequence of float
        geodetic latitude (degrees)
    lon : sequence of float
        geodetic longitude (degrees)
    ell : Ellipsoid, optional
          reference ellipsoid
    deg : bool, optional
         degrees input/output  (False: radians in/out)

    Returns
    -------
    latbar, lonbar: float
        geographic mean latitude, longitude
    """

    if deg:
        lat, lon = radians(lat), radians(lon)

    lat = geodetic2authalic(lat, ell, deg=False)

    x, y, z = sph2cart(lon, lat, array(1.0))
    lonbar, latbar, _ = cart2sph(x.sum(), y.sum(), z.sum())
    latbar = authalic2geodetic(latbar, ell, deg=False)

    if deg:
        latbar, lonbar = degrees(latbar), degrees(lonbar)
    return latbar, lonbar
