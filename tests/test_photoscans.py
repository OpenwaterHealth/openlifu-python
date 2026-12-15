from __future__ import annotations

import importlib.resources
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import ExifTags, Image
from vtk import VTK_UNSIGNED_SHORT, vtkImageData, vtkPoints, vtkPolyData

from openlifu.db.database import Database
from openlifu.nav.photoscan import (
    Photoscan,
    _make_pairs_sequential,
    _make_pairs_sequential_loop,
    _make_pairs_spatial,
    _save_resized_image,
    apply_exif_orientation_numpy,
    convert_between_ras_and_lps,
    convert_numpy_to_vtkimage,
    get_meshroom_pipeline_names,
    load_data_from_filepaths,
    load_data_from_photoscan,
    preprocess_image_modnet,
)


@pytest.mark.parametrize("orientation", [1, 6])
def test_resized_image_exif(tmp_path: Path, orientation: int):
    """Keep the stored pixel dimensions independent of the display rotation."""
    source = tmp_path / "source.jpg"
    output = tmp_path / "resized.jpg"
    tags = ExifTags.Base
    exif = Image.Exif()
    exif[tags.Make] = "Google"
    exif[tags.Model] = "Pixel 10a"
    exif[tags.Orientation] = orientation
    exif[tags.ImageWidth], exif[tags.ImageLength] = 400, 300
    exif[ExifTags.IFD.Exif] = {
        tags.ExifImageWidth: 400,
        tags.ExifImageHeight: 300,
        tags.FocalLength: 5,
    }
    Image.new("RGB", (400, 300)).save(source, exif=exif)
    original = source.read_bytes()
    with Image.open(source) as image:
        _save_resized_image(image.resize((136, 102)), output)

    assert source.read_bytes() == original
    with Image.open(output) as image:
        metadata = image.getexif()
        camera = metadata.get_ifd(ExifTags.IFD.Exif)
        assert (metadata[tags.ImageWidth], metadata[tags.ImageLength]) == image.size
        assert (camera[tags.ExifImageWidth], camera[tags.ExifImageHeight]) == image.size
        assert metadata[tags.Orientation] == orientation
        assert metadata[tags.Make] == "Google"
        assert metadata[tags.Model] == "Pixel 10a"
        assert camera[tags.FocalLength] == 5


def test_resized_image_without_exif(tmp_path: Path):
    output = tmp_path / "untagged.jpg"
    _save_resized_image(Image.new("RGB", (32, 24)), output)
    with Image.open(output) as image:
        assert not image.getexif()


@pytest.fixture()
def example_database(tmp_path:Path) -> Database:
    """Example database in a temporary directory"""
    shutil.copytree(Path(__file__).parent/'resources/example_db', tmp_path/"example_db")
    return Database(tmp_path/"example_db")

@pytest.fixture()
def example_photoscan() -> Photoscan:
    return Photoscan.from_file(Path(__file__).parent/'resources/example_db/subjects/example_subject/sessions/example_session/photoscans/example_photoscan/example_photoscan.json')

@pytest.mark.parametrize("compact_representation", [True, False])
def test_serialize_deserialize_photoscan(example_photoscan : Photoscan, compact_representation: bool):
    reconstructed_photoscan =  example_photoscan.from_json(example_photoscan.to_json(compact_representation))
    assert example_photoscan == reconstructed_photoscan

def test_load_photoscan(example_database:Database, tmp_path:Path):

    subject_id = "example_subject"
    session_id = "example_session"
    photoscan_id = "example_photoscan"
    photoscan_info = example_database.get_photoscan_absolute_filepaths_info(subject_id, session_id, photoscan_id)
    [model, texture] = load_data_from_filepaths(photoscan_info["model_abspath"], photoscan_info["texture_abspath"])
    assert model is not None
    assert texture is not None
    assert isinstance(model, vtkPolyData)
    assert isinstance(texture,vtkImageData)

    # From photoscan object
    photoscan_metadata_filepath = example_database.get_photoscan_metadata_filepath(subject_id, session_id, photoscan_id)
    photoscan = Photoscan.from_file(photoscan_metadata_filepath)
    [model, texture] = load_data_from_photoscan(photoscan, parent_dir = Path(photoscan_metadata_filepath).parent)
    assert model is not None
    assert texture is not None
    assert isinstance(model, vtkPolyData)
    assert isinstance(texture,vtkImageData)

    bogus_file = Path(tmp_path/"test_db_files/bogus_photoscan.pdf")
    bogus_file.parent.mkdir(parents=True, exist_ok=True)
    bogus_file.touch()
    with pytest.raises(ValueError, match="not supported by reader"):
        load_data_from_filepaths(photoscan_info["model_abspath"], bogus_file)
    with pytest.raises(ValueError, match="not supported by reader"):
        load_data_from_filepaths(bogus_file,photoscan_info["texture_abspath"])

    # File does not exist
    bogus_file = Path(tmp_path/"test_db_files/bogus_photoscan.obj")
    with pytest.raises(FileNotFoundError, match="does not exist"):
        load_data_from_filepaths(bogus_file, photoscan_info["texture_abspath"])

def test_convert_between_ras_and_lps():

    # Create example data
    examplePointSet = vtkPolyData()
    points = vtkPoints()

    # Add known points in LPS coordinate space
    points.InsertNextPoint(10, 20, 30)  # Example point in LPS
    points.InsertNextPoint(-15, 25, -35)
    points.InsertNextPoint(0, 0, 0)
    examplePointSet.SetPoints(points)

    expected_ras_points = [
        (-10, -20, 30),  # Flip the sign of X and Y coordinates
        (15, -25, -35),
        (0, 0, 0)
        ]

    convertedPointSet = convert_between_ras_and_lps(examplePointSet)
    converted_points = convertedPointSet.GetPoints()
    for i in range(converted_points.GetNumberOfPoints()):
        # Compare each transformed point with expected RAS points
        converted_point = np.array(convertedPointSet.GetPoint(i))
        expected_point = np.array(expected_ras_points[i])
        np.testing.assert_array_almost_equal(converted_point, expected_point)

def test_convert_numpy_to_vtkimage():

    # Create a dummy 3x2 RGB image as a numpy array with dtype uint16
    dummy_image = np.array(
        [[[65535, 0, 0], [0, 65535, 0]],
         [[0, 0, 65535], [65535, 65535, 65535]],
         [[100, 200, 300], [400, 500, 600]],],
        dtype=np.uint16
    )

    # Convert the numpy array to vtkImageData
    vtk_image = convert_numpy_to_vtkimage(dummy_image)

    # Check dimensions
    assert(vtk_image.GetDimensions() == (dummy_image.shape[1], dummy_image.shape[0],1))

    # Check scalar type and number of components
    vtk_array = vtk_image.GetPointData().GetScalars()
    assert(vtk_array.GetNumberOfComponents() == 3)
    assert(vtk_array.GetDataType() == VTK_UNSIGNED_SHORT)

    # Probe specific coordinates and compare values
    for i in range(dummy_image.shape[0]):
        for j in range(dummy_image.shape[1]):
            # Get the expected RGB values from the numpy array
            expected_rgb = dummy_image[i, j]

            # Compute the flat index of the pixel in vtkImageData
            flat_index = i * dummy_image.shape[1] + j

            # Get the RGB values from vtkImageData
            vtk_rgb = [
                vtk_array.GetComponent(flat_index, 0),
                vtk_array.GetComponent(flat_index, 1),
                vtk_array.GetComponent(flat_index, 2),
            ]

            # Assert that the values are equal
            assert(list(vtk_rgb) ==  list(expected_rgb))

def test_resource_import():
    """Ensure that a meshroom pipeline resource file can be imported"""
    pipeline_path = importlib.resources.files("openlifu.nav.meshroom_pipelines") / "default_pipeline.mg"
    assert pipeline_path.exists()

def test_get_meshroom_pipeline_names():
    """Verify that get_meshroom_pipeline_names gets us a nonempty list of strings"""
    pipeline_names = get_meshroom_pipeline_names()
    assert len(pipeline_names) > 0
    assert isinstance(pipeline_names[0],str)

def test_apply_exif_orientation_numpy():
    """Verify apply_exif_orientation_numpy is consistent with PIL and inverse is consistent"""
    img = np.array([[0,1],[2,3]])

    # Values calculated with PIL ImageOps.exif_transpose
    data = {
        0: np.array([[0, 1], [2, 3]]), # < 1 do nothing
        1: np.array([[0, 1], [2, 3]]),
        2: np.array([[1, 0], [3, 2]]),
        3: np.array([[3, 2], [1, 0]]),
        4: np.array([[2, 3], [0, 1]]),
        5: np.array([[0, 2], [1, 3]]),
        6: np.array([[2, 0], [3, 1]]),
        7: np.array([[3, 1], [2, 0]]),
        8: np.array([[1, 3], [0, 2]]),
        9: np.array([[0, 1], [2, 3]]), # > 8 do nothing
    }

    for orientation, datum in data.items():
        img_tform = apply_exif_orientation_numpy(img, orientation)
        np.testing.assert_array_equal(datum, img_tform)

    # Test inverse is consistent
    for orientation in range(9):
        img_tform = apply_exif_orientation_numpy(img, orientation)
        img_recon = apply_exif_orientation_numpy(img_tform, orientation, inverse=True)
        np.testing.assert_array_equal(img, img_recon)

def test_preprocess_image_modnet():
    """Verify preprocess_image_modnet resize image correctly"""
    assert preprocess_image_modnet(np.zeros((400, 600, 3))).shape == (1,3,384, 576)
    assert preprocess_image_modnet(np.zeros((600, 700, 3))).shape == (1,3,512,576)
    assert preprocess_image_modnet(np.zeros((400, 300, 3))).shape == (1, 3, 672, 512)

def test_make_pairs_sequential_loop():
    """Verify _make_pairs_sequential_loop works correctly"""
    expected_all_way_three = [['a', 'b', 'c'], ['b', 'c']]
    #no window_radius
    assert _make_pairs_sequential_loop(['a','b','c'], window_radius=None) == expected_all_way_three
    #2*window_radius + 1 == list length
    assert _make_pairs_sequential_loop(['a','b','c'], window_radius=1) == expected_all_way_three
    #2*window_radius + 1 > list length
    assert _make_pairs_sequential_loop(['a','b','c'], window_radius=2) == expected_all_way_three
    #usual case
    expected = [['a', 'b', 'c', 'e', 'f'],
                ['b', 'c', 'd', 'f'],
                ['c', 'd', 'e'],
                ['d', 'e', 'f'],
                ['e', 'f']]
    assert _make_pairs_sequential_loop(['a','b','c','d','e','f'], window_radius=2) == expected

def test_make_pairs_sequential():
    """Verify _make_pairs_sequential works correctly"""
    rows = _make_pairs_sequential(['a', 'b', 'c', 'd'],window_radius=1)
    expected = [['a', 'b'],
                ['b', 'c'],
                ['c', 'd']]
    assert rows == expected
    rows = _make_pairs_sequential(['a', 'b', 'c', 'd'],window_radius=2)
    expected = [['a', 'b', 'c'],
                ['b', 'c', 'd'],
                ['c', 'd']]
    assert rows == expected
    expected_exhaustive = [['a', 'b', 'c', 'd'],
                           ['b', 'c', 'd'],
                           ['c', 'd']]
    rows = _make_pairs_sequential(['a', 'b', 'c', 'd'],window_radius=3)
    assert rows == expected_exhaustive
    rows = _make_pairs_sequential(['a', 'b', 'c', 'd'],window_radius=5)
    assert rows == expected_exhaustive

def test_make_pairs_spatial():
    """Verify _make_pairs_spatial works correctly"""
    rows = _make_pairs_spatial(['a', 'b', 'c', 'd', 'e'],num_neighbors=1, locations=[(20,0,0),(10,0,0),(5,0,0),(2,0,0), (0,0,0)])
    expected = [['a', 'b'],
                ['b', 'c'],
                ['c', 'd'],
                ['d', 'e']]
    assert rows == expected
    rows = _make_pairs_spatial(['a', 'b', 'c', 'd', 'e'],num_neighbors=2, locations=[(20,0,0),(10,0,0),(5,0,0),(2,0,0), (0,0,0)])
    expected = [['a', 'b', 'c'],
                ['b', 'c', 'd'],
                ['c', 'd', 'e'],
                ['d', 'e']]
    assert rows == expected
    rows = _make_pairs_spatial(['a', 'b', 'c', 'd', 'e'],num_neighbors=3, locations=[(20,0,0),(10,0,0),(5,0,0),(2,0,0), (0,0,0)])
    expected = [['a', 'b', 'c', 'd'],
                ['b', 'c', 'd', 'e'],
                ['c', 'd', 'e'],
                ['d', 'e']]
    assert rows == expected
    rows = _make_pairs_spatial(['a', 'b', 'c', 'd', 'e'],num_neighbors=5, locations=[(20,0,0),(10,0,0),(5,0,0),(2,0,0), (0,0,0)])
    expected = [['a', 'b', 'c', 'd', 'e'],
                ['b', 'c', 'd', 'e'],
                ['c', 'd', 'e'],
                ['d', 'e']]
    assert rows == expected

    #test on circle
    N = 8
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False)
    x = np.cos(angles)
    y = np.sin(angles)
    z = np.zeros(N)
    locations = list(zip(x, y, z))
    rows = _make_pairs_spatial(['a', 'b', 'c', 'd', 'e', 'f','g', 'h'],num_neighbors=2, locations=locations)
    expected = [['a', 'b', 'h'],
                ['b', 'c'],
                ['c', 'd'],
                ['d', 'e'],
                ['e', 'f'],
                ['f', 'g'],
                ['g', 'h']]
    assert rows == expected
