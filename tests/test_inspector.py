import sys
import types
import zipfile

import pytest

from fitchip.core.cal.backend import ErrorCode
from fitchip.core.inspector import ModelInvalidError, inspect_model


def test_tflite_ops_and_io(tiny_tflite):
    meta = inspect_model(tiny_tflite)
    assert meta.format == "tflite"
    assert meta.op_counts == {"ADD": 1}
    assert meta.num_ops == 1
    assert meta.inputs == [{"name": "input", "shape": [1, 4], "dtype": "float32"}]
    assert meta.outputs == [{"name": "output", "shape": [1, 4], "dtype": "float32"}]
    assert meta.is_quantized is False


def test_tflite_weights_and_liveness_peak(tiny_tflite):
    meta = inspect_model(tiny_tflite)
    assert meta.weights_bytes == 16          # 4 x float32 constant
    # input (16 B) and output (16 B) are live simultaneously; the constant
    # lives in flash and must not count toward the arena peak.
    assert meta.intermediate_peak_bytes == 32


def test_int8_model_detected_as_quantized(tiny_tflite_int8):
    meta = inspect_model(tiny_tflite_int8)
    assert meta.is_quantized is True
    assert meta.inputs[0]["dtype"] == "int8"


def test_invalid_file_raises_value_error(tmp_path):
    bogus = tmp_path / "bogus.tflite"
    bogus.write_bytes(b"not a flatbuffer")
    with pytest.raises(ValueError):
        inspect_model(bogus)


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        inspect_model(tmp_path / "missing.tflite")


def test_unknown_extension_rejected(tmp_path):
    weird = tmp_path / "model.bin"
    weird.write_bytes(b"")
    with pytest.raises(ValueError, match="format"):
        inspect_model(weird)


def test_corrupt_tflite_with_header_raises_model_invalid(tmp_path):
    bogus = tmp_path / "corrupt.tflite"
    bogus.write_bytes(b"\x00\x00\x00\x00TFL3" + b"\xff" * 16)
    with pytest.raises(ModelInvalidError) as exc_info:
        inspect_model(bogus)
    assert exc_info.value.error.code == ErrorCode.MODEL_INVALID


def test_corrupt_onnx_raises_model_invalid(tmp_path):
    bogus = tmp_path / "corrupt.onnx"
    bogus.write_bytes(b"not an onnx protobuf")
    with pytest.raises(ModelInvalidError) as exc_info:
        inspect_model(bogus)
    assert exc_info.value.error.code == ErrorCode.MODEL_INVALID


def test_truncated_keras_zip_raises_model_invalid(tmp_path):
    bogus = tmp_path / "truncated.keras"
    bogus.write_bytes(b"PK\x03\x04truncated-zip")
    with pytest.raises(ModelInvalidError) as exc_info:
        inspect_model(bogus)
    assert exc_info.value.error.code == ErrorCode.MODEL_INVALID
    assert exc_info.value.error.raw


def test_corrupt_keras_json_raises_model_invalid(tmp_path):
    bogus = tmp_path / "badjson.keras"
    with zipfile.ZipFile(bogus, "w") as zf:
        zf.writestr("config.json", "{not json")
    with pytest.raises(ModelInvalidError) as exc_info:
        inspect_model(bogus)
    assert exc_info.value.error.code == ErrorCode.MODEL_INVALID
    assert exc_info.value.error.raw


def test_corrupt_h5_without_h5py_raises_model_invalid(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "h5py", None)
    bogus = tmp_path / "corrupt.h5"
    bogus.write_bytes(b"not an hdf5 file")
    with pytest.raises(ModelInvalidError) as exc_info:
        inspect_model(bogus)
    assert exc_info.value.error.code == ErrorCode.MODEL_INVALID


def test_corrupt_h5_oserror_raises_model_invalid_with_raw(monkeypatch, tmp_path):
    def fake_file(*args, **kwargs):
        raise OSError("Unable to synchronously open file (file signature not found)")

    monkeypatch.setitem(sys.modules, "h5py", types.SimpleNamespace(File=fake_file))
    bogus = tmp_path / "corrupt.h5"
    bogus.write_bytes(b"\x89HDF\r\n\x1a\ncorrupt")
    with pytest.raises(ModelInvalidError) as exc_info:
        inspect_model(bogus)
    assert exc_info.value.error.code == ErrorCode.MODEL_INVALID
    assert "Unable to synchronously open file" in exc_info.value.error.raw


def test_corrupt_torchscript_zip_raises_model_invalid(monkeypatch, tmp_path):
    bogus = tmp_path / "corrupt.pt"
    with zipfile.ZipFile(bogus, "w") as zf:
        zf.writestr("archive/constants.pkl", b"bad")
        zf.writestr("archive/code/__torch__.py", "bad")

    def fake_jit_load(*args, **kwargs):
        raise RuntimeError("PytorchStreamReader failed")

    fake_torch = types.SimpleNamespace(jit=types.SimpleNamespace(load=fake_jit_load))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    with pytest.raises(ModelInvalidError) as exc_info:
        inspect_model(bogus)
    assert exc_info.value.error.code == ErrorCode.MODEL_INVALID
    assert "PytorchStreamReader failed" in exc_info.value.error.raw


def test_corrupt_pt2_raises_model_invalid(monkeypatch, tmp_path):
    non_zip = tmp_path / "nonzip.pt2"
    non_zip.write_bytes(b"not a pt2")
    with pytest.raises(ModelInvalidError) as exc_info:
        inspect_model(non_zip)
    assert exc_info.value.error.code == ErrorCode.MODEL_INVALID

    bad_zip = tmp_path / "corrupt.pt2"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("garbage.txt", "nope")

    def fake_export_load(*args, **kwargs):
        raise RuntimeError("Invalid pt2 archive")

    fake_torch = types.SimpleNamespace(export=types.SimpleNamespace(load=fake_export_load))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    with pytest.raises(ModelInvalidError) as exc_info:
        inspect_model(bad_zip)
    assert exc_info.value.error.code == ErrorCode.MODEL_INVALID
    assert "Invalid pt2 archive" in exc_info.value.error.raw


def test_corrupt_pte_raises_model_invalid(tmp_path):
    bogus = tmp_path / "corrupt.pte"
    bogus.write_bytes(b"not a pte")
    with pytest.raises(ModelInvalidError) as exc_info:
        inspect_model(bogus)
    assert exc_info.value.error.code == ErrorCode.MODEL_INVALID


def test_corrupt_saved_model_pb_raises_model_invalid(monkeypatch, tmp_path):
    sm = tmp_path / "corrupt_sm"
    sm.mkdir()
    (sm / "saved_model.pb").write_bytes(b"\xff\xff\xffcorrupt-protobuf")

    class DecodeError(Exception):
        pass

    class FakeSavedModel:
        def ParseFromString(self, data):
            raise DecodeError("Error parsing message")

    fake_pb2 = types.SimpleNamespace(SavedModel=FakeSavedModel)
    fake_tf = types.SimpleNamespace(
        core=types.SimpleNamespace(protobuf=types.SimpleNamespace(saved_model_pb2=fake_pb2))
    )
    monkeypatch.setitem(sys.modules, "tensorflow", fake_tf)
    monkeypatch.setitem(sys.modules, "tensorflow.core", fake_tf.core)
    monkeypatch.setitem(sys.modules, "tensorflow.core.protobuf", fake_tf.core.protobuf)
    monkeypatch.setitem(
        sys.modules, "tensorflow.core.protobuf.saved_model_pb2", fake_pb2
    )

    with pytest.raises(ModelInvalidError) as exc_info:
        inspect_model(sm)
    assert exc_info.value.error.code == ErrorCode.MODEL_INVALID
    assert "Error parsing message" in exc_info.value.error.raw
