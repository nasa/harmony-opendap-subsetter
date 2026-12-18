"""This module includes functions that support bounding box spatial subsets.
This includes both geographically gridded data and projected grids.

Using prefetched dimension variables, in full, from the OPeNDAP
server, and the index ranges that correspond to the regions of these
variables within the specified bounding box are identified. These index
ranges are then returned to the `hoss.subset.subset_granule` function to
be combined with any other index ranges (e.g., temporal).

If the bounding box crosses the longitudinal edge of the grid for a
geographically gridded granule, the full longitudinal range of each
variable is retrieved. The ranges of data for each variable outside of the
bounding box are set to the variable fill value.

An example of this would be for the RSSMIF16D data which have a
grid with 0 ≤ longitude (degrees) < 360. The Harmony message will specify
a bounding box within -180 ≤ longitude (degrees) < 180. If the western edge
is west of the Prime Meridian and the eastern edge is east of it, then the
box will cross the RSSMIF16D grid edge.

For example: [W, S, E, N] = [-20, -90, 20, 90]

"""

import numpy as np
from harmony_service_lib.exceptions import NoDataException
from harmony_service_lib.message import Message
from netCDF4 import Dataset
from numpy.ma.core import MaskedArray
from varinfo import VariableFromDmr, VarInfoFromDmr

from hoss.bbox_utilities import (
    BBox,
    get_bounding_box_longitude_span,
    get_geographic_bbox,
    get_harmony_message_bbox,
    get_shape_file_geojson,
)
from hoss.coordinate_utilities import (
    create_dimension_arrays_from_coordinates,
    create_dimension_arrays_from_geotransform,
    get_coordinate_variables,
    get_dimension_array_names,
    get_variables_with_anonymous_dims,
)
from hoss.dimension_utilities import (
    IndexRange,
    IndexRanges,
    get_dimension_bounds,
    get_dimension_index_range,
    get_index_range_from_selection,
    get_pixel_edges,
)
from hoss.exceptions import InvalidRequestedRange
from hoss.projection_utilities import (
    get_geographic_spatial_extent,
    get_master_geotransform,
    get_projected_x_y_extents,
    get_projected_x_y_variables,
    get_variable_crs,
)


def get_spatial_index_ranges(
    required_variables: set[str],
    varinfo: VarInfoFromDmr,
    dimensions_path: str,
    harmony_message: Message,
    shape_file_path: str = None,
) -> IndexRanges:
    """Return a dictionary containing indices that correspond to the minimum
    and maximum extents for all horizontal spatial coordinate variables
    that support all end-user requested variables. This includes both
    geographic and projected horizontal coordinates:

    index_ranges = {'/latitude': (12, 34), '/longitude': (56, 78),
                    '/x': (20, 42), '/y': (31, 53)}

    If geographic dimensions are present and only a shape file has been
    specified, a minimally encompassing bounding box will be found in order
    to determine the longitude and latitude extents.

    For projected grids, coordinate dimensions must be considered in x, y
    pairs. The minimum and/or maximum values of geographically defined
    shapes in the target projected grid may be midway along an exterior
    edge of the shape, rather than a known coordinate vertex. For this
    reason, a minimum grid resolution in geographic coordinates will be
    determined for each projected coordinate variable pairs. The input
    bounding box or shape file will be populated with additional points
    around the exterior of the user-defined GeoJSON shape, to ensure the
    correct extents are derived.

    If geographic and projected dimensions are not specified in the granule,
    the coordinate datasets are used to calculate the x-y dimensions and the index ranges
    are calculated similar to a projected grid.

    """
    bounding_box = get_harmony_message_bbox(harmony_message)
    index_ranges = {}

    geographic_dimensions = varinfo.get_geographic_spatial_dimensions(
        required_variables
    )
    projected_dimensions = varinfo.get_projected_spatial_dimensions(required_variables)
    non_spatial_variables = required_variables.difference(
        varinfo.get_spatial_dimensions(required_variables)
    )
    out_of_range_variables = set()
    with Dataset(dimensions_path, 'r') as dimensions_file:
        if geographic_dimensions:
            # If there is no bounding box, but there is a shape file, calculate
            # a bounding box to encapsulate the GeoJSON shape:
            if bounding_box is None and shape_file_path is not None:
                geojson_content = get_shape_file_geojson(shape_file_path)
                bounding_box = get_geographic_bbox(geojson_content)

            for dimension in geographic_dimensions:
                try:
                    index_ranges[dimension] = get_geographic_index_range(
                        dimension, varinfo, dimensions_file, bounding_box
                    )
                except InvalidRequestedRange:
                    out_of_range_variables.add(dimension)

        if projected_dimensions:
            for non_spatial_variable in non_spatial_variables:
                try:
                    index_ranges.update(
                        get_projected_x_y_index_ranges(
                            non_spatial_variable,
                            varinfo,
                            dimensions_file,
                            index_ranges,
                            bounding_box=bounding_box,
                            shape_file_path=shape_file_path,
                        )
                    )
                except InvalidRequestedRange:
                    out_of_range_variables.add(non_spatial_variable)

        variables_with_anonymous_dims = get_variables_with_anonymous_dims(
            varinfo, required_variables
        )

        for variable_with_anonymous_dims in variables_with_anonymous_dims:
            try:
                latitude_coordinates, longitude_coordinates = get_coordinate_variables(
                    varinfo, [variable_with_anonymous_dims]
                )

                if latitude_coordinates and longitude_coordinates:
                    index_ranges.update(
                        get_x_y_index_ranges_from_coordinates(
                            variable_with_anonymous_dims,
                            varinfo,
                            dimensions_file,
                            varinfo.get_variable(latitude_coordinates[0]),
                            varinfo.get_variable(longitude_coordinates[0]),
                            index_ranges,
                            bounding_box=bounding_box,
                            shape_file_path=shape_file_path,
                        )
                    )
            except InvalidRequestedRange:
                out_of_range_variables.add(variable_with_anonymous_dims)

    if out_of_range_variables:
        raise NoDataException(
            f'Spatial subset request outside supported dimension range for {out_of_range_variables}'
        )

    return index_ranges


def get_projected_x_y_index_ranges(
    non_spatial_variable: str,
    varinfo: VarInfoFromDmr,
    dimensions_file: Dataset,
    index_ranges: IndexRanges,
    bounding_box: BBox = None,
    shape_file_path: str = None,
) -> IndexRanges:
    """This function returns a dictionary containing the minimum and maximum
    index ranges for a pair of projection x and y coordinates, e.g.:

    index_ranges = {'/x': (20, 42), '/y': (31, 53)}

    First, the dimensions of the input, non-spatial variable are checked
    for associated projection x and y coordinates. If these are present,
    and they have not already been added to the `index_ranges` cache, the
    extents of the input spatial subset are determined in these projected
    coordinates. This requires the derivation of a minimum resolution of
    the target grid in geographic coordinates. Points must be placed along
    the exterior of the spatial subset shape. All points are then projected
    from a geographic Coordinate Reference System (CRS) to the target grid
    CRS. The minimum and maximum values are then derived from these
    projected coordinate points.

    """
    projected_x, projected_y = get_projected_x_y_variables(
        varinfo, non_spatial_variable
    )

    if (
        projected_x is not None
        and projected_y is not None
        and not set((projected_x, projected_y)).issubset(set(index_ranges.keys()))
    ):
        crs = get_variable_crs(non_spatial_variable, varinfo)

        x_y_extents = get_projected_x_y_extents(
            dimensions_file[projected_x][:],
            dimensions_file[projected_y][:],
            crs,
            shape_file=shape_file_path,
            bounding_box=bounding_box,
        )

        x_bounds = get_dimension_bounds(projected_x, varinfo, dimensions_file)
        y_bounds = get_dimension_bounds(projected_y, varinfo, dimensions_file)

        x_index_ranges = get_dimension_index_range(
            dimensions_file[projected_x][:],
            x_y_extents['x_min'],
            x_y_extents['x_max'],
            bounds_values=x_bounds,
        )

        y_index_ranges = get_dimension_index_range(
            dimensions_file[projected_y][:],
            x_y_extents['y_min'],
            x_y_extents['y_max'],
            bounds_values=y_bounds,
        )

        x_y_index_ranges = {projected_x: x_index_ranges, projected_y: y_index_ranges}
    else:
        x_y_index_ranges = {}

    return x_y_index_ranges


def get_x_y_index_ranges_from_coordinates(
    non_spatial_variable: str,
    varinfo: VarInfoFromDmr,
    prefetch_coordinate_datasets: Dataset,
    latitude_coordinate: VariableFromDmr,
    longitude_coordinate: VariableFromDmr,
    index_ranges: IndexRanges,
    bounding_box: BBox = None,
    shape_file_path: str = None,
) -> IndexRanges:
    """This function returns a dictionary containing the minimum and maximum
    index ranges for the projected_x and projected_y recalculated dimension scales

    index_ranges = {'projected_x': (20, 42), 'projected_y': (31, 53)}

    This method is called when the CF standards are not followed
    in the source granule and only coordinate datasets are provided.
    The coordinate datasets along with the crs is used to calculate
    the x-y projected dimension scales. The dimensions of the input,
    non-spatial variable are checked for associated coordinates. If
    these are present, and they have not already been added to the
    `index_ranges` cache, the extents of the input spatial subset
    are determined in these projected coordinates. The minimum and
    maximum values are then derived from these projected coordinate
    points.

    """
    projected_dimension_names = get_dimension_array_names(varinfo, non_spatial_variable)

    crs = get_variable_crs(non_spatial_variable, varinfo)
    master_geotransform = get_master_geotransform(non_spatial_variable, varinfo)
    if master_geotransform:
        dimension_arrays = create_dimension_arrays_from_geotransform(
            prefetch_coordinate_datasets,
            latitude_coordinate,
            projected_dimension_names,
            master_geotransform,
        )
    else:
        dimension_arrays = create_dimension_arrays_from_coordinates(
            prefetch_coordinate_datasets,
            latitude_coordinate,
            longitude_coordinate,
            crs,
            projected_dimension_names,
        )

    projected_y, projected_x = dimension_arrays.keys()

    if not set((projected_x, projected_y)).issubset(set(index_ranges.keys())):
        geographic_spatial_extent = get_geographic_spatial_extent(
            non_spatial_variable, varinfo
        )
        x_y_extents = get_projected_x_y_extents(
            dimension_arrays[projected_x][:],
            dimension_arrays[projected_y][:],
            crs,
            shape_file=shape_file_path,
            bounding_box=bounding_box,
            geographic_spatial_extent=geographic_spatial_extent,
        )

        x_index_ranges = get_dimension_index_range(
            dimension_arrays[projected_x][:],
            x_y_extents['x_min'],
            x_y_extents['x_max'],
            bounds_values=None,
        )
        y_index_ranges = get_dimension_index_range(
            dimension_arrays[projected_y][:],
            x_y_extents['y_min'],
            x_y_extents['y_max'],
            bounds_values=None,
        )
        x_y_index_ranges = {projected_x: x_index_ranges, projected_y: y_index_ranges}
    else:
        x_y_index_ranges = {}

    return x_y_index_ranges


def get_longitude_index_range(
    bounding_box: BBox,
    longitude_array: MaskedArray,
    bounds_array: MaskedArray | None = None,
) -> IndexRange:
    """Return the index range of the longitude pixels that overlap the bbox.

    Longitude is periodic, and a grid may count it from -180 to 180 or from
    0 to 360 degrees east. To be independent of that choice, longitude is
    measured as a distance towards east from the western edge of the
    bounding box, modulo 360 degrees. On that scale the bounding box always
    spans from 0 to `get_bounding_box_longitude_span` degrees, whether or not
    it crosses the Antimeridian or the Prime Meridian. Each pixel has a start
    (its western edge, from 0 to 360) and an end (the start plus the pixel
    width):

        0          span                                360   distance (degrees)
        |-----------|                                   |    bounding box
           [--]                                              selected
                  [--]                                       selected
                         [--]                                not selected
                                                      [--]   selected

    The first two pixels start inside the bbox. The last pixel starts west
    of the bounding box and continues past its western edge, which shows
    as an end larger than 360 degrees.

    A pixel is selected if it overlaps the bounding box by more than a small
    `precision`. The precision guards against rounding in the stored
    longitudes: an edge of a pixel and an edge of the bounding box that are
    meant to be the same longitude can differ slightly, and without a
    tolerance the pixel on the far side of that edge would be selected for an
    overlap of that size. As a consequence, a pixel that overlaps the bounding
    box by less than the precision is not selected.

    A bounding box with no longitudinal width selects the pixel that contains
    its longitude, or both pixels if that longitude lies on the edge between
    them (within one precision). A bounding box too narrow to overlap any
    pixel by more than the precision is treated the same way.

    The selected pixels are returned as an `IndexRange`. If they continue
    from the last pixel of the grid to the first, the minimum index is larger
    than the maximum index (see `get_index_range_from_selection`). If no
    pixel is selected, an `InvalidRequestedRange` exception is raised.

    """
    longitude_span = get_bounding_box_longitude_span(bounding_box)

    # Edge case: single-value dimension with no bounds
    if bounds_array is None and longitude_array.size == 1:
        # Measure the pixel center from bounding_box.west
        offset = np.mod(float(longitude_array[0]) - bounding_box.west, 360.0)
        if offset > longitude_span:
            raise InvalidRequestedRange()

        return (0, 0)

    lower_edges, upper_edges = get_pixel_edges(longitude_array, bounds_array)
    pixel_widths = upper_edges - lower_edges

    # Minimum required overlap for selection
    precision = max(np.min(pixel_widths) / 1000.0, 0.0001)

    # Pixel edges measured from the western extent of the bbox
    pixel_starts = np.mod(lower_edges - bounding_box.west, 360.0)
    pixel_ends = pixel_starts + pixel_widths

    # Point selection rule: Pixels that contain the western longitude of the bbox,
    # or have an edge within one precision of it.
    point_selection = (pixel_starts <= precision) | (pixel_ends >= 360.0 - precision)

    if longitude_span > 0:
        # Range selection rule: Pixels that start before the eastern extent of the
        # bbox, or those that continue past 360 degrees.
        selected = (pixel_starts < longitude_span - precision) | (
            pixel_ends > 360.0 + precision
        )
        if not selected.any() and longitude_span < 2.0 * precision:
            # A very narrow bbox can straddle a pixel edge and overlap neither
            # pixel by more than the precision.
            selected = point_selection
    else:
        selected = point_selection

    return get_index_range_from_selection(selected)


def get_geographic_index_range(
    dimension: str,
    varinfo: VarInfoFromDmr,
    dimensions_file: Dataset,
    bounding_box: BBox,
) -> IndexRange:
    """Extract the indices that correspond to the minimum and maximum extents
    for a specific geographic dimension (longitude or latitude). For
    longitudes, the index range covers the pixels that overlap the bounding
    box, as determined by `get_longitude_index_range`. If these pixels cross
    the longitudinal edge of the grid, this will be later identified by the
    minimum extent index being larger than the maximum extent index.

    The return value from this function is an `IndexRange` tuple of format:
    (minimum_index, maximum_index).

    """
    variable = varinfo.get_variable(dimension)
    bounds = get_dimension_bounds(dimension, varinfo, dimensions_file)

    if variable.is_latitude():
        # dimension_utilities.get_dimension_index_range will determine if the
        # dimension is ascending or descending, and flip the North and South
        # values if the dimension is descending.
        return get_dimension_index_range(
            dimensions_file[dimension][:],
            bounding_box.south,
            bounding_box.north,
            bounds_values=bounds,
        )

    return get_longitude_index_range(
        bounding_box, dimensions_file[dimension][:], bounds
    )
