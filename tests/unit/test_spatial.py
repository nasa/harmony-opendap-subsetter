from shutil import rmtree
from tempfile import mkdtemp
from unittest import TestCase
from unittest.mock import ANY, call, patch

import numpy as np
from harmony_service_lib.exceptions import NoDataException
from harmony_service_lib.message import Message
from netCDF4 import Dataset
from numpy.testing import assert_array_equal
from pyproj import CRS
from varinfo import VarInfoFromDmr

from hoss.bbox_utilities import BBox
from hoss.dimension_utilities import get_bounds_array
from hoss.exceptions import InvalidRequestedRange
from hoss.spatial import (
    get_geographic_index_range,
    get_longitude_index_range,
    get_projected_x_y_index_ranges,
    get_spatial_index_ranges,
    get_x_y_index_ranges_from_coordinates,
)


class TestSpatial(TestCase):
    """A class for testing functions in the hoss.spatial module."""

    @classmethod
    def setUpClass(cls):
        cls.varinfo = VarInfoFromDmr(
            'tests/data/rssmif16d_example.dmr',
            config_file='tests/data/test_subsetter_config.json',
        )
        cls.test_dir = 'tests/output'

    def setUp(self):
        self.test_dir = mkdtemp()

    def tearDown(self):
        rmtree(self.test_dir)

    def test_get_spatial_index_ranges_projected(self):
        """Ensure that correct index ranges can be calculated for an ABoVE
        TVPRM granule. This granule has variables that use a grid with an
        Albers Conic Equal Area projection, in the Alaska region.

        """
        with self.subTest('Spatial request range within granule region'):
            harmony_message = Message({'subset': {'bbox': [-160, 68, -145, 70]}})
            above_varinfo = VarInfoFromDmr('tests/data/ABoVE_TVPRM_example.dmr')

            self.assertDictEqual(
                get_spatial_index_ranges(
                    {'/NEE', '/x', '/y', '/time'},
                    above_varinfo,
                    'tests/data/ABoVE_TVPRM_prefetch.nc4',
                    harmony_message,
                ),
                {'/x': (37, 56), '/y': (7, 26)},
            )
        with self.subTest('Spatial request outside granule'):
            harmony_message = Message({'subset': {'bbox': [120, -70, 140, -68]}})
            with self.assertRaises(NoDataException) as context:
                get_spatial_index_ranges(
                    {'/NEE', '/x', '/y', '/time'},
                    above_varinfo,
                    'tests/data/ABoVE_TVPRM_prefetch.nc4',
                    harmony_message,
                )
            self.assertEqual(
                context.exception.message,
                "Spatial subset request outside supported dimension range for {'/NEE'}",
            )
        with self.subTest('Spatial request outside granule - multiple variables'):
            harmony_message = Message({'subset': {'bbox': [120, -70, 140, -68]}})
            with self.assertRaises(NoDataException) as context:
                get_spatial_index_ranges(
                    {'/NEE', '/lat', '/lon', '/x', '/y', '/time'},
                    above_varinfo,
                    'tests/data/ABoVE_TVPRM_prefetch.nc4',
                    harmony_message,
                )

            self.assertIn(
                "Spatial subset request outside supported dimension range for ",
                context.exception.message,
            )
            self.assertIn('/NEE', context.exception.message)
            self.assertIn('/lat', context.exception.message)
            self.assertIn('/lon', context.exception.message)

    def test_get_spatial_index_ranges_projected_from_coordinates(self):
        """Ensure that correct index ranges can be calculated for a SMAP L3
        granule. This granule has variables that do no have dimensions, but
        they have coordinate attributes.

        """
        with self.subTest('Subset 2d SMAP L3'):
            harmony_message = Message({'subset': {'bbox': [2, 54, 42, 72]}})
            smap_varinfo = VarInfoFromDmr(
                'tests/data/SC_SPL3SMP_008.dmr',
                'SPL3SMP',
                'hoss/hoss_config.json',
            )
            prefetch_path = 'tests/data/SC_SPL3SMP_009_prefetch.nc4'
            required_variables = {
                '/Soil_Moisture_Retrieval_Data_AM/surface_flag',
                '/Soil_Moisture_Retrieval_Data_PM/surface_flag_pm',
                '/Soil_Moisture_Retrieval_Data_AM/latitude',
                '/Soil_Moisture_Retrieval_Data_AM/longitude',
                '/Soil_Moisture_Retrieval_Data_PM/latitude_pm',
                '/Soil_Moisture_Retrieval_Data_PM/longitude_pm',
            }
            expected_index_ranges = {
                '/Soil_Moisture_Retrieval_Data_AM/latitude_/Soil_Moisture_Retrieval_Data_AM/longitude/x_dim': (
                    487,
                    594,
                ),
                '/Soil_Moisture_Retrieval_Data_AM/latitude_/Soil_Moisture_Retrieval_Data_AM/longitude/y_dim': (
                    9,
                    38,
                ),
                '/Soil_Moisture_Retrieval_Data_PM/latitude_pm_/Soil_Moisture_Retrieval_Data_PM/longitude_pm/x_dim': (
                    487,
                    594,
                ),
                '/Soil_Moisture_Retrieval_Data_PM/latitude_pm_/Soil_Moisture_Retrieval_Data_PM/longitude_pm/y_dim': (
                    9,
                    38,
                ),
            }

            index_ranges = get_spatial_index_ranges(
                required_variables,
                smap_varinfo,
                prefetch_path,
                harmony_message,
            )
            self.assertDictEqual(
                index_ranges,
                expected_index_ranges,
            )
        with self.subTest('Subset 3d SMAP L3'):
            harmony_message = Message({'subset': {'bbox': [2, 54, 42, 72]}})
            smap_varinfo = VarInfoFromDmr(
                'tests/data/SC_SPL3FTP_004.dmr',
                'SPL3FTP',
                'hoss/hoss_config.json',
            )
            prefetch_path = 'tests/data/SC_SPL3FTP_004_prefetch.nc4'
            required_variables = {
                '/Freeze_Thaw_Retrieval_Data_Global/surface_flag',
                '/Freeze_Thaw_Retrieval_Data_Global/latitude',
                '/Freeze_Thaw_Retrieval_Data_Global/longitude',
            }
            expected_index_ranges = {
                '/Freeze_Thaw_Retrieval_Data_Global/x_dim': (487, 594),
                '/Freeze_Thaw_Retrieval_Data_Global/y_dim': (9, 38),
            }

            self.assertDictEqual(
                get_spatial_index_ranges(
                    required_variables,
                    smap_varinfo,
                    prefetch_path,
                    harmony_message,
                ),
                expected_index_ranges,
            )

        with self.subTest('projection gridded with coordinates NoDataException'):
            harmony_message = Message(
                {'subset': {'bbox': [-179.9, -89.8, -179.8, -89.5]}}
            )
            smap_varinfo = VarInfoFromDmr(
                'tests/data/SC_SPL3FTP_004.dmr',
                'SPL3FTP',
                'hoss/hoss_config.json',
            )
            prefetch_path = 'tests/data/SC_SPL3FTP_004_Polar_prefetch.nc4'
            required_variables = {
                '/Freeze_Thaw_Retrieval_Data_Polar/surface_flag',
                '/Freeze_Thaw_Retrieval_Data_Polar/latitude',
                '/Freeze_Thaw_Retrieval_Data_Polar/longitude',
            }
            with self.assertRaises(NoDataException) as context:
                index_ranges = get_spatial_index_ranges(
                    required_variables,
                    smap_varinfo,
                    prefetch_path,
                    harmony_message,
                )
            expected_substrings = [
                "Spatial subset request outside supported dimension range for",
                "/Freeze_Thaw_Retrieval_Data_Polar/surface_flag",
                "/Freeze_Thaw_Retrieval_Data_Polar/latitude",
                "/Freeze_Thaw_Retrieval_Data_Polar/longitude",
            ]

            actual_message = context.exception.message
            for substring in expected_substrings:
                self.assertIn(substring, actual_message)

    def test_get_spatial_index_ranges_geographic(self):
        """Ensure that correct index ranges can be calculated for:

        - Latitude dimensions
        - Longitude dimensions (continuous ranges)
        - Longitude dimensions (bounding box crossing grid edge)
        - Latitude dimension (descending)
        - Longitude dimension (descending, not crossing grid edge)
        - Values that are exactly halfway between pixels.

        This test will use the valid range of the RSSMIF16D collection,
        such that 0 ≤ longitude (degrees east) ≤ 360.

        """
        test_file_name = f'{self.test_dir}/test.nc'
        harmony_message_ints = Message({'subset': {'bbox': [160, 45, 200, 85]}})
        harmony_message_floats = Message(
            {'subset': {'bbox': [160.1, 44.9, 200.1, 84.9]}}
        )
        harmony_message_all_lons = Message({'subset': {'bbox': [-180, 45, 180, 85]}})

        with Dataset(test_file_name, 'w', format='NETCDF4') as test_file:
            test_file.createDimension('latitude', size=180)
            test_file.createDimension('longitude', size=360)

            test_file.createVariable('latitude', float, dimensions=('latitude',))
            test_file['latitude'][:] = np.linspace(-89.5, 89.5, 180)
            test_file['latitude'].setncatts({'units': 'degrees_north'})

            test_file.createVariable('longitude', float, dimensions=('longitude',))
            test_file['longitude'][:] = np.linspace(0.5, 359.5, 360)
            test_file['longitude'].setncatts({'units': 'degrees_east'})

        with self.subTest('Latitude dimension, halfway between pixels'):
            # latitude[134] = 44.5, latitude[135] = 45.5:
            # Southern extent = 45 => index = 135 (min index so round up)
            # latitude[174] = 84.5, latitude[175] = 85.5:
            # Northern extent = 85 => index = 174 (max index so round down)
            self.assertDictEqual(
                get_spatial_index_ranges(
                    {'/latitude'}, self.varinfo, test_file_name, harmony_message_ints
                ),
                {'/latitude': (135, 174)},
            )

        with self.subTest('Latitude dimension, not halfway between pixels'):
            # latitude[134] = 44.5, latitude[135] = 45.5:
            # Southern extent = 44.9 => index = 134
            # latitude[174] = 84.5, latitude[175] = 85.5:
            # Northern extent = 84.9 => index = 174
            self.assertDictEqual(
                get_spatial_index_ranges(
                    {'/latitude'}, self.varinfo, test_file_name, harmony_message_floats
                ),
                {'/latitude': (134, 174)},
            )

        with self.subTest('Longitude dimension, bounding box within grid'):
            # longitude[159] = 159.5, longitude[160] = 160.5:
            # Western extent = 160 => index = 160 (min index so round up)
            # longitude[199] = 199.5, longitude[200] = 200.5:
            # Eastern extent = 200 => index = 199 (max index so round down)
            self.assertDictEqual(
                get_spatial_index_ranges(
                    {'/longitude'}, self.varinfo, test_file_name, harmony_message_ints
                ),
                {'/longitude': (160, 199)},
            )

        with self.subTest('Longitude, bounding box crosses grid edge'):
            # longitude[339] = 339.5, longitude[340] = 340.5:
            # Western longitude = -20 => 340 => index = 340 (min index, so round up)
            # longitude[19] = 19.5, longitude[20] = 20.5:
            # Eastern longitude = 20 => index 19 (max index, so round down)
            harmony_message_crossing = Message({'subset': {'bbox': [-20, 45, 20, 85]}})
            self.assertDictEqual(
                get_spatial_index_ranges(
                    {'/longitude'},
                    self.varinfo,
                    test_file_name,
                    harmony_message_crossing,
                ),
                {'/longitude': (340, 19)},
            )

        with self.subTest('Longitude, bounding box spans all longitudes'):
            # The bounding box spans all longitudes.
            self.assertDictEqual(
                get_spatial_index_ranges(
                    {'/longitude'},
                    self.varinfo,
                    test_file_name,
                    harmony_message_all_lons,
                ),
                {'/longitude': (0, 359)},
            )

        with Dataset(test_file_name, 'w', format='NETCDF4') as test_file:
            test_file.createDimension('latitude', size=180)
            test_file.createDimension('longitude', size=360)

            test_file.createVariable('latitude', float, dimensions=('latitude',))
            test_file['latitude'][:] = np.linspace(89.5, -89.5, 180)
            test_file['latitude'].setncatts({'units': 'degrees_north'})

            test_file.createVariable('longitude', float, dimensions=('longitude',))
            test_file['longitude'][:] = np.linspace(359.5, 0.5, 360)
            test_file['longitude'].setncatts({'units': 'degrees_east'})

        with self.subTest('Descending dimensions, not halfway between pixels'):
            # latitude[4] = 85.5, latitude[5] = 84.5, lat = 84.9 => index = 5
            # latitude[44] = 45.5, latitude[45] = 44.5, lat = 44.9 => index = 45
            # longitude[159] = 200.5, longitude[160] = 199.5, lon = 200.1 => 159
            # longitude[199] = 160.5, longitude[200] = 159.5, lon = 160.1 => 199
            self.assertDictEqual(
                get_spatial_index_ranges(
                    {'/latitude', '/longitude'},
                    self.varinfo,
                    test_file_name,
                    harmony_message_floats,
                ),
                {'/latitude': (5, 45), '/longitude': (159, 199)},
            )

        with self.subTest('Descending dimensions, halfway between pixels'):
            # latitude[4] = 85.5, latitude[5] = 84.5, lat = 85 => index = 5
            # latitude[44] = 45.5, latitude[45] = 44.5, lat = 45 => index = 44
            # longitude[159] = 200.5, longitude[160] = 199.5, lon = 200 => index = 160
            # longitude[199] = 160.5, longitude[200] = 159.5, lon = 160 => index = 199
            self.assertDictEqual(
                get_spatial_index_ranges(
                    {'/latitude', '/longitude'},
                    self.varinfo,
                    test_file_name,
                    harmony_message_ints,
                ),
                {'/latitude': (5, 44), '/longitude': (160, 199)},
            )

        with self.subTest('Descending longitude, bounding box spans all longitudes'):
            self.assertDictEqual(
                get_spatial_index_ranges(
                    {'/longitude'},
                    self.varinfo,
                    test_file_name,
                    harmony_message_all_lons,
                ),
                {'/longitude': (0, 359)},
            )

        with self.subTest('Geographic dimensions - one dimension out of range'):
            harmony_message = Message(
                {'subset': {'bbox': [-179.9, -89.8, -179.8, -89.5]}}
            )
            smap_varinfo = VarInfoFromDmr(
                'tests/data/ATL16_prefetch.dmr',
                'ATL16',
                'hoss/hoss_config.json',
            )
            prefetch_path = 'tests/data/ATL16_prefetch.nc4'
            required_variables = {
                '/npolar_grid_lat',
                '/npolar_grid_lon',
                '/npolar_asr',
            }
            with self.assertRaises(NoDataException) as context:
                get_spatial_index_ranges(
                    required_variables,
                    smap_varinfo,
                    prefetch_path,
                    harmony_message,
                )
            self.assertEqual(
                context.exception.message,
                "Spatial subset request outside supported dimension range for {'/npolar_grid_lat'}",
            )

        with self.subTest(
            'NoDataException test for Geographic dimensions with - 2 dimensions out of range'
        ):

            test_file_name1 = f'{self.test_dir}/test1.nc'
            harmony_message_outofrange = Message(
                {'subset': {'bbox': [-170, -44.9, -160, -22.9]}}
            )

            with Dataset(test_file_name1, 'w', format='NETCDF4') as test_file1:
                test_file1.createDimension('latitude', size=90)
                test_file1.createDimension('longitude', size=180)

                test_file1.createVariable('latitude', float, dimensions=('latitude',))
                test_file1['latitude'][:] = np.linspace(0, 89.5, 90)
                test_file1['latitude'].setncatts({'units': 'degrees_north'})

                test_file1.createVariable('longitude', float, dimensions=('longitude',))
                test_file1['longitude'][:] = np.linspace(0.5, 179.5, 180)
                test_file1['longitude'].setncatts({'units': 'degrees_east'})

                with self.assertRaises(NoDataException) as context:
                    get_spatial_index_ranges(
                        {'/latitude', '/longitude'},
                        self.varinfo,
                        test_file_name1,
                        harmony_message_outofrange,
                    )
                self.assertIn(
                    "Spatial subset request outside supported dimension range for ",
                    context.exception.message,
                )
                self.assertIn(
                    '/latitude',
                    context.exception.message,
                )
                self.assertIn(
                    '/longitude',
                    context.exception.message,
                )

    def test_get_spatial_index_ranges_all_longitudes(self):
        """Ensure a bounding box that spans all longitudes retrieves all
        longitude pixels for grids with the first pixel centered on the
        Antimeridian.

        The MERRA-2 cases use the M2T1NXSLV DMR and prefetch output in
        tests/data (576 longitudes from -180 to 179.375 degrees east). The
        MERRA-21C cases recreate the grid of the granule
        GEOS.m21c.asm.adg_tavg_1hr_glo_L1152x721_slv.1999-01-01T00:30Z.nc4
        (1152 longitudes from -180 to 179.6875 degrees east, 721 latitudes
        from -90 to 90 degrees north), using the M2T1NXSLV DMR for variable
        metadata, as both have the same /lat and /lon dimension variables.

        """
        merra_varinfo = VarInfoFromDmr(
            'tests/data/M2T1NXSLV_example.dmr',
            short_name='M2T1NXSLV',
            config_file='hoss/hoss_config.json',
        )
        merra_2 = 'tests/data/M2T1NXSLV_prefetch.nc4'
        merra_21c = f'{self.test_dir}/merra_21c_prefetch.nc4'

        with Dataset(merra_21c, 'w', format='NETCDF4') as test_file:
            test_file.createDimension('lat', size=721)
            test_file.createDimension('lon', size=1152)

            test_file.createVariable('lat', float, dimensions=('lat',))
            test_file['lat'][:] = np.linspace(-90, 90, 721)
            test_file['lat'].setncatts({'units': 'degrees_north'})

            test_file.createVariable('lon', float, dimensions=('lon',))
            test_file['lon'][:] = np.linspace(-180, 179.6875, 1152)
            test_file['lon'].setncatts({'units': 'degrees_east'})

        # Latitude index ranges for -5 to 5 degrees north on each grid:
        latitude_ranges = {merra_2: (170, 190), merra_21c: (340, 380)}

        test_args = [
            ['MERRA-2, all longitudes', merra_2, -180, 180, (0, 575)],
            # Excluded longitudes are exactly the first pixel, which is omitted:
            ['MERRA-2, first pixel excluded', merra_2, -179.6875, 179.6875, (1, 575)],
            # E = 179.9 lies in the first pixel, which covers the Antimeridian:
            ['MERRA-2, E in first pixel', merra_2, 170, 179.9, (560, 0)],
            ['MERRA-21C, all longitudes', merra_21c, -180, 180, (0, 1151)],
            ['MERRA-21C, E in first pixel', merra_21c, -180, 179.9, (0, 1151)],
            # E = 180 lies in the first pixel, so the range crosses the grid edge:
            ['MERRA-21C, crosses grid edge', merra_21c, 170, 180, (1120, 0)],
        ]

        for description, path, west, east, longitude_range in test_args:
            with self.subTest(description):
                self.assertDictEqual(
                    get_spatial_index_ranges(
                        {'/T2M', '/lat', '/lon', '/time'},
                        merra_varinfo,
                        path,
                        Message({'subset': {'bbox': [west, -5, east, 5]}}),
                    ),
                    {'/lat': latitude_ranges[path], '/lon': longitude_range},
                )

    def test_get_x_y_index_ranges_with_configured_spatial_extent(
        self,
    ):
        """Ensure that x and y index ranges are accurately calculated for
        collections which have the geographic spatial extent configured.
        The example used in this test is for the SMAP SPL3FTP collection,
        which has polar and global grids and the polar grid is configured with
        spatial extent in the northern hemisphere.

        """

        with self.subTest('Polar variable subset in the north'):
            harmony_message = Message({'subset': {'bbox': [12.0, 38, 36.0, 68.0]}})
            smap_varinfo = VarInfoFromDmr(
                'tests/data/SC_SPL3FTP_004.dmr',
                'SPL3FTP',
                'hoss/hoss_config.json',
            )
            prefetch_path = 'tests/data/SC_SPL3FTP_004_Polar_prefetch.nc4'
            required_variables = {
                '/Freeze_Thaw_Retrieval_Data_Polar/surface_flag',
                '/Freeze_Thaw_Retrieval_Data_Polar/latitude',
                '/Freeze_Thaw_Retrieval_Data_Polar/longitude',
            }
            expected_ranges = {
                '/Freeze_Thaw_Retrieval_Data_Polar/x_dim': (264, 341),
                '/Freeze_Thaw_Retrieval_Data_Polar/y_dim': (304, 402),
            }
            self.assertDictEqual(
                get_spatial_index_ranges(
                    required_variables,
                    smap_varinfo,
                    prefetch_path,
                    harmony_message,
                ),
                expected_ranges,
            )

        with self.subTest('Polar variable subset in the south'):
            harmony_message = Message({'subset': {'bbox': [12.0, -30, 36.0, -10]}})
            smap_varinfo = VarInfoFromDmr(
                'tests/data/SC_SPL3FTP_004.dmr',
                'SPL3FTP',
                'hoss/hoss_config.json',
            )
            prefetch_path = 'tests/data/SC_SPL3FTP_004_Polar_prefetch.nc4'
            required_variables = {
                '/Freeze_Thaw_Retrieval_Data_Polar/surface_flag',
                '/Freeze_Thaw_Retrieval_Data_Polar/latitude',
                '/Freeze_Thaw_Retrieval_Data_Polar/longitude',
            }
            with self.assertRaises(NoDataException) as context:
                get_spatial_index_ranges(
                    required_variables,
                    smap_varinfo,
                    prefetch_path,
                    harmony_message,
                )
            expected_substrings = [
                "Spatial subset request outside supported dimension range for",
                "/Freeze_Thaw_Retrieval_Data_Polar/surface_flag",
                "/Freeze_Thaw_Retrieval_Data_Polar/latitude",
                "/Freeze_Thaw_Retrieval_Data_Polar/longitude",
            ]

            actual_message = context.exception.message
            for substring in expected_substrings:
                self.assertIn(substring, actual_message)

    @patch('hoss.spatial.get_dimension_index_range')
    @patch('hoss.spatial.get_projected_x_y_extents')
    def test_get_x_y_index_ranges_from_coordinates(
        self,
        mock_get_x_y_extents,
        mock_get_dimension_index_range,
    ):
        """Ensure that x and y index ranges are only requested only when there are
        no projected dimensions and when there are coordinate datasets,
        and the values have not already been calculated.

        The example used in this test is for the SMAP SPL3SMP collection,
        (SMAP L3 Radiometer Global Daily 36 km EASE-Grid Soil Moisture)
        which has a Equal-Area Scalable Earth Grid (EASE-Grid 2.0) CRS for
        a projected grid which is lambert_cylindrical_equal_area projection

        """
        smap_varinfo = VarInfoFromDmr(
            'tests/data/SC_SPL3SMP_008.dmr',
            'SPL3SMP',
            'hoss/hoss_config.json',
        )
        smap_file_path = 'tests/data/SC_SPL3SMP_008_prefetch.nc4'
        expected_index_ranges = {
            '/Soil_Moisture_Retrieval_Data_AM/latitude_/Soil_Moisture_Retrieval_Data_AM/longitude/x_dim': (
                487,
                595,
            ),
            '/Soil_Moisture_Retrieval_Data_AM/latitude_/Soil_Moisture_Retrieval_Data_AM/longitude/y_dim': (
                9,
                38,
            ),
        }
        bbox = BBox(2, 54, 42, 72)

        latitude_coordinate = smap_varinfo.get_variable(
            '/Soil_Moisture_Retrieval_Data_AM/latitude'
        )
        longitude_coordinate = smap_varinfo.get_variable(
            '/Soil_Moisture_Retrieval_Data_AM/longitude'
        )

        crs = CRS.from_cf(
            {
                'false_easting': 0.0,
                'false_northing': 0.0,
                'longitude_of_central_meridian': 0.0,
                'standard_parallel': 30.0,
                'grid_mapping_name': 'lambert_cylindrical_equal_area',
            }
        )

        x_y_extents = {
            'x_min': 192972.56050179302,
            'x_max': 4052423.7705376535,
            'y_min': 5930779.396449475,
            'y_max': 6979878.9118312765,
        }

        mock_get_x_y_extents.return_value = x_y_extents

        # When ranges are derived, they are first calculated for x, then y:
        mock_get_dimension_index_range.side_effect = [(487, 595), (9, 38)]

        with self.subTest(
            'Projected grid from coordinates gets expected dimension ranges'
        ):
            with Dataset(smap_file_path, 'r') as smap_prefetch:
                self.assertDictEqual(
                    get_x_y_index_ranges_from_coordinates(
                        '/Soil_Moisture_Retrieval_Data_AM/surface_flag',
                        smap_varinfo,
                        smap_prefetch,
                        latitude_coordinate,
                        longitude_coordinate,
                        {},
                        bounding_box=bbox,
                        shape_file_path=None,
                    ),
                    expected_index_ranges,
                )

                mock_get_x_y_extents.assert_called_once_with(
                    ANY,
                    ANY,
                    crs,
                    shape_file=None,
                    bounding_box=bbox,
                    geographic_spatial_extent=None,
                )

                self.assertEqual(mock_get_dimension_index_range.call_count, 2)
                mock_get_dimension_index_range.assert_has_calls(
                    [
                        call(
                            ANY,
                            x_y_extents['x_min'],
                            x_y_extents['x_max'],
                            bounds_values=None,
                        ),
                        call(
                            ANY,
                            x_y_extents['y_min'],
                            x_y_extents['y_max'],
                            bounds_values=None,
                        ),
                    ]
                )

        mock_get_x_y_extents.reset_mock()
        mock_get_dimension_index_range.reset_mock()

        with self.subTest('Function does not rederive known index ranges'):
            with Dataset(smap_file_path, 'r') as smap_prefetch:
                self.assertDictEqual(
                    get_x_y_index_ranges_from_coordinates(
                        '/Soil_Moisture_Retrieval_Data_AM/surface_flag',
                        smap_varinfo,
                        smap_prefetch,
                        latitude_coordinate,
                        longitude_coordinate,
                        expected_index_ranges,
                        bounding_box=bbox,
                        shape_file_path=None,
                    ),
                    {},
                )

            mock_get_x_y_extents.assert_not_called()
            mock_get_dimension_index_range.assert_not_called()

    @patch('hoss.spatial.get_dimension_index_range')
    @patch('hoss.spatial.get_projected_x_y_extents')
    def test_get_projected_x_y_index_ranges(
        self, mock_get_x_y_extents, mock_get_dimension_index_range
    ):
        """Ensure that x and y index ranges are only requested when there are
        projected grid dimensions, and the values have not already been
        calculated.

        The example used in this test is for the ABoVE TVPRM collection,
        which uses an Albers Conical Equal Area CRS for a projected grid,
        with data in Alaska.

        """
        above_varinfo = VarInfoFromDmr('tests/data/ABoVE_TVPRM_example.dmr')
        above_file_path = 'tests/data/ABoVE_TVPRM_prefetch.nc4'
        expected_index_ranges = {'/x': (37, 56), '/y': (7, 26)}
        bbox = BBox(-160, 68, -145, 70)

        crs = CRS.from_cf(
            {
                'false_easting': 0.0,
                'false_northing': 0.0,
                'latitude_of_projection_origin': 40.0,
                'longitude_of_central_meridian': -96.0,
                'standard_parallel': [50.0, 70.0],
                'long_name': 'CRS definition',
                'longitude_of_prime_meridian': 0.0,
                'semi_major_axis': 6378137.0,
                'inverse_flattening': 298.257222101,
                'grid_mapping_name': 'albers_conical_equal_area',
            }
        )

        x_y_extents = {
            'x_min': -2273166.953240025,
            'x_max': -1709569.3224678137,
            'y_min': 3832621.3156695124,
            'y_max': 4425654.159834823,
        }

        mock_get_x_y_extents.return_value = x_y_extents

        # When ranges are derived, they are first calculated for x, then y:
        mock_get_dimension_index_range.side_effect = [(37, 56), (7, 26)]

        with self.subTest('Projected grid gets expected dimension ranges'):
            with Dataset(above_file_path, 'r') as above_prefetch:
                self.assertDictEqual(
                    get_projected_x_y_index_ranges(
                        '/NEE', above_varinfo, above_prefetch, {}, bounding_box=bbox
                    ),
                    expected_index_ranges,
                )

                # Assertions don't like direct comparisons of numpy arrays, so
                # have to extract the call arguments and compare those
                mock_get_x_y_extents.assert_called_once_with(
                    ANY, ANY, crs, shape_file=None, bounding_box=bbox
                )

                actual_x_values = mock_get_x_y_extents.call_args_list[0][0][0]
                actual_y_values = mock_get_x_y_extents.call_args_list[0][0][1]

                assert_array_equal(actual_x_values, above_prefetch['/x'][:])
                assert_array_equal(actual_y_values, above_prefetch['/y'][:])

                self.assertEqual(mock_get_dimension_index_range.call_count, 2)
                mock_get_dimension_index_range.assert_has_calls(
                    [
                        call(
                            ANY,
                            x_y_extents['x_min'],
                            x_y_extents['x_max'],
                            bounds_values=None,
                        ),
                        call(
                            ANY,
                            x_y_extents['y_min'],
                            x_y_extents['y_max'],
                            bounds_values=None,
                        ),
                    ]
                )
                assert_array_equal(
                    mock_get_dimension_index_range.call_args_list[0][0][0],
                    above_prefetch['/x'][:],
                )
                assert_array_equal(
                    mock_get_dimension_index_range.call_args_list[1][0][0],
                    above_prefetch['/y'][:],
                )

        mock_get_x_y_extents.reset_mock()
        mock_get_dimension_index_range.reset_mock()

        with self.subTest('Non projected grid not try to get index ranges'):
            with Dataset(above_file_path, 'r') as above_prefetch:
                self.assertDictEqual(
                    get_projected_x_y_index_ranges(
                        '/x', above_varinfo, above_prefetch, {}, bounding_box=bbox
                    ),
                    {},
                )

            mock_get_x_y_extents.assert_not_called()
            mock_get_dimension_index_range.assert_not_called()

        with self.subTest('Function does not rederive known index ranges'):
            with Dataset(above_file_path, 'r') as above_prefetch:
                self.assertDictEqual(
                    get_projected_x_y_index_ranges(
                        '/NEE',
                        above_varinfo,
                        above_prefetch,
                        expected_index_ranges,
                        bounding_box=bbox,
                    ),
                    {},
                )

            mock_get_x_y_extents.assert_not_called()
            mock_get_dimension_index_range.assert_not_called()

    def test_get_longitude_index_range(self):
        """Ensure the longitude pixels that overlap a bounding box are selected
        for grids with different longitude ranges and pixel alignments. The
        grids are the longitude dimension variables of these collections:

        MERRA-2 (M2T1NXSLV): 576 pixels centered from -180 to 179.375
        degrees east, so the first pixel spans the Antimeridian (from
        -180.3125 to -179.6875 degrees east).

        MERRA-21C: 1152 pixels centered from -180 to 179.6875 degrees east,
        as in GEOS.m21c.asm.adg_tavg_1hr_glo_L1152x721_slv granules. The
        first pixel also spans the Antimeridian (from -180.15625 to
        -179.84375 degrees east).

        GPM_3IMERGHH: 3600 pixels from -180 to 180 degrees east, with a
        bounds variable.

        RSSMIF16D: 1440 pixels centered from 0.125 to 359.875 degrees east,
        in ascending and descending order. The outer edges of the first
        the last pixel are at 0 and 360 deg east.

        ATL16: 120 edge-aligned pixels from -180 to 180 degrees east, with
        the bounds that HOSS creates for edge-aligned dimensions.

        TEMPO O3PROF L3: 3875 pixels centered from -167.98 to -13.02
        degrees east, which do not cover all longitudes.

        """
        with Dataset('tests/data/M2T1NXSLV_prefetch.nc4', 'r') as prefetch:
            merra_2 = (prefetch['/lon'][:], None)

        merra_21c = (np.ma.masked_array(np.linspace(-180, 179.6875, 1152)), None)

        with Dataset('tests/data/GPM_3IMERGHH_prefetch.nc4', 'r') as prefetch:
            gpm = (prefetch['/Grid/lon'][:], prefetch['/Grid/lon_bnds'][:])
            gpm_no_bounds = (prefetch['/Grid/lon'][:], None)

        with Dataset('tests/data/f16_ssmis_lat_lon.nc', 'r') as prefetch:
            rss = (prefetch['/longitude'][:], None)
            rss_descending = (prefetch['/longitude'][::-1], None)

        with Dataset('tests/data/ATL16_prefetch.nc4', 'r') as prefetch:
            atl16 = (
                prefetch['/global_grid_lon'][:],
                get_bounds_array(prefetch, '/global_grid_lon'),
            )

        with Dataset('tests/data/TEMPO_O3PROF_L3_prefetch.nc4', 'r') as prefetch:
            tempo = (prefetch['/longitude'][:], None)

        test_args = [
            ['MERRA-2, all longitudes', merra_2, -180, 180, (0, 575)],
            ['MERRA-2, E in first pixel', merra_2, -180, 179.9, (0, 575)],
            ['MERRA-2, first pixel excluded', merra_2, -179.6875, 179.6875, (1, 575)],
            ['MERRA-2, E in first pixel, W = 170', merra_2, 170, 179.9, (560, 0)],
            ['MERRA-2, E = 180', merra_2, 170, 180, (560, 0)],
            ['MERRA-2, crosses Antimeridian', merra_2, 170, -170, (560, 16)],
            ['MERRA-2, point in first pixel', merra_2, 179.8, 179.8, (0, 0)],
            ['MERRA-2, point on pixel edge', merra_2, -179.6875, -179.6875, (0, 1)],
            ['MERRA-21C, all longitudes', merra_21c, -180, 180, (0, 1151)],
            ['MERRA-21C, E in first pixel', merra_21c, -180, 179.9, (0, 1151)],
            ['MERRA-21C, E = 180', merra_21c, 170, 180, (1120, 0)],
            ['GPM, all longitudes', gpm, -180, 180, (0, 3599)],
            ['GPM, western edge', gpm, -180, -170, (0, 99)],
            ['GPM, within grid', gpm, 60, 75, (2400, 2549)],
            ['GPM, crosses Antimeridian', gpm, 170, -170, (3500, 99)],
            ['GPM, point on Antimeridian', gpm, -180, -180, (3599, 0)],
            ['GPM, no bounds, crosses', gpm_no_bounds, 170, -170, (3500, 99)],
            ['RSSMIF16D, all longitudes', rss, -180, 180, (0, 1439)],
            ['RSSMIF16D, W = -180, E = 0', rss, -180, 0, (720, 1439)],
            ['RSSMIF16D, crosses grid edge', rss, -15, 15, (1380, 59)],
            ['RSSMIF16D, crosses Antimeridian', rss, 170, -170, (680, 759)],
            ['RSSMIF16D, edge pixels', rss, -0.1, 0.1, (1439, 0)],
            ['RSSMIF16D descending, all', rss_descending, -180, 180, (0, 1439)],
            ['RSSMIF16D descending, E = 0', rss_descending, -180, 0, (0, 719)],
            ['RSSMIF16D descending, crosses', rss_descending, -15, 15, (1380, 59)],
            ['ATL16, all longitudes', atl16, -180, 180, (0, 119)],
            ['ATL16, crosses Antimeridian', atl16, 170, -170, (116, 3)],
            ['ATL16, first pixel', atl16, -180, -177, (0, 0)],
            ['TEMPO, all longitudes', tempo, -180, 180, (0, 3874)],
            ['TEMPO, within grid', tempo, -120, -100, (1200, 1699)],
            ['TEMPO, overlaps both edges', tempo, -20, -160, (3700, 199)],
            ['TEMPO, outer half of last pixel', tempo, -13.01, 0, (3874, 3874)],
        ]

        for description, grid, west, east, expected_range in test_args:
            with self.subTest(description):
                self.assertTupleEqual(
                    get_longitude_index_range(BBox(west, -10, east, 10), *grid),
                    expected_range,
                )

        with self.subTest('Bounding box does not overlap the grid'):
            with self.assertRaises(InvalidRequestedRange):
                get_longitude_index_range(BBox(-10, -10, 10, 10), *tempo)

        with self.subTest('Single pixel without bounds, contained'):
            self.assertTupleEqual(
                get_longitude_index_range(
                    BBox(170, -10, -170, 10), np.ma.masked_array([180.0])
                ),
                (0, 0),
            )

        with self.subTest('Single pixel without bounds, not contained'):
            with self.assertRaises(InvalidRequestedRange):
                get_longitude_index_range(
                    BBox(-10, -10, 10, 10), np.ma.masked_array([180.0])
                )

    @patch('hoss.spatial.get_longitude_index_range')
    @patch('hoss.spatial.get_dimension_index_range')
    def test_get_geographic_index_range(
        self, mock_get_dimension_index_range, mock_get_longitude_index_range
    ):
        """Ensure both a latitude and longitude variable is correctly handled.

        The numpy arrays cannot be compared directly as part of the
        `unittest.mock.Mock.assert_called_once_with`, and so require the
        use of `numpy.testing.assert_array_equal`.

        """
        bounding_box = BBox(10, 20, 30, 40)
        mock_get_dimension_index_range.return_value = (1, 2)
        mock_get_longitude_index_range.return_value = (3, 4)

        with self.subTest('Latitude variable'):
            with Dataset('tests/data/f16_ssmis_lat_lon.nc', 'r') as prefetch:
                self.assertTupleEqual(
                    get_geographic_index_range(
                        '/latitude', self.varinfo, prefetch, bounding_box
                    ),
                    (1, 2),
                )

                mock_get_dimension_index_range.assert_called_once_with(
                    ANY, bounding_box.south, bounding_box.north, bounds_values=None
                )
                assert_array_equal(
                    mock_get_dimension_index_range.call_args_list[0][0][0],
                    prefetch['/latitude'][:],
                )
                mock_get_longitude_index_range.assert_not_called()

            mock_get_dimension_index_range.reset_mock()

        with self.subTest('Longitude variable'):
            with Dataset('tests/data/f16_ssmis_lat_lon.nc', 'r') as prefetch:
                self.assertEqual(
                    get_geographic_index_range(
                        '/longitude', self.varinfo, prefetch, bounding_box
                    ),
                    (3, 4),
                )

                mock_get_longitude_index_range.assert_called_once_with(
                    bounding_box, ANY, None
                )
                assert_array_equal(
                    mock_get_longitude_index_range.call_args_list[0][0][1],
                    prefetch['/longitude'][:],
                )
                mock_get_dimension_index_range.assert_not_called()

            mock_get_longitude_index_range.reset_mock()

    @patch('hoss.spatial.get_longitude_index_range')
    @patch('hoss.spatial.get_dimension_index_range')
    def test_get_geographic_index_range_bounds(
        self, mock_get_dimension_index_range, mock_get_longitude_index_range
    ):
        """Ensure the expected bounds values can be extracted for a variable
        that has the appropriate metadata, and that these bounds values are
        used in the call to `get_dimension_index_range` (latitude) or
        `get_longitude_index_range` (longitude).

        """
        gpm_varinfo = VarInfoFromDmr(
            'tests/data/GPM_3IMERGHH_example.dmr', short_name='GPM_3IMERGHH'
        )
        bounding_box = BBox(10, 20, 30, 40)
        mock_get_dimension_index_range.return_value = (1, 2)
        mock_get_longitude_index_range.return_value = (3, 4)

        with self.subTest('Latitude variable with bounds'):
            with Dataset('tests/data/GPM_3IMERGHH_prefetch.nc4', 'r') as prefetch:
                self.assertEqual(
                    get_geographic_index_range(
                        '/Grid/lat', gpm_varinfo, prefetch, bounding_box
                    ),
                    (1, 2),
                )

                mock_get_dimension_index_range.assert_called_once_with(
                    ANY, bounding_box.south, bounding_box.north, bounds_values=ANY
                )
                assert_array_equal(
                    mock_get_dimension_index_range.call_args_list[0][0][0],
                    prefetch['/Grid/lat'][:],
                )
                assert_array_equal(
                    mock_get_dimension_index_range.call_args_list[0][1][
                        'bounds_values'
                    ],
                    prefetch['/Grid/lat_bnds'][:],
                )

            mock_get_dimension_index_range.reset_mock()

        with self.subTest('Longitude variable with bounds'):
            with Dataset('tests/data/GPM_3IMERGHH_prefetch.nc4', 'r') as prefetch:
                self.assertEqual(
                    get_geographic_index_range(
                        '/Grid/lon', gpm_varinfo, prefetch, bounding_box
                    ),
                    (3, 4),
                )

                mock_get_longitude_index_range.assert_called_once_with(
                    bounding_box, ANY, ANY
                )
                assert_array_equal(
                    mock_get_longitude_index_range.call_args_list[0][0][1],
                    prefetch['/Grid/lon'][:],
                )
                assert_array_equal(
                    mock_get_longitude_index_range.call_args_list[0][0][2],
                    prefetch['/Grid/lon_bnds'][:],
                )
                mock_get_dimension_index_range.assert_not_called()

            mock_get_longitude_index_range.reset_mock()
