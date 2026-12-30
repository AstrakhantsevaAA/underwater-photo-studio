from pathlib import Path
import io
import numpy as np
from PIL import Image
import tifffile
import pytest
from engine import (decode, encode, apply, statistics, automatic_settings, PRESETS, Settings,
                    split_view, resize_preview, convert_gpr)

def example():
    return np.random.default_rng(42).uniform(0, 1, (90, 120, 3)).astype(np.float32)

@pytest.mark.parametrize("preset", PRESETS)
def test_presets(preset):
    a=example(); before=a.copy()
    b=apply(a, PRESETS[preset])
    assert b.shape==a.shape and np.isfinite(b).all()
    assert 0<=b.min()<=b.max()<=1
    assert np.array_equal(a,before)

def test_reset():
    a=example(); assert np.array_equal(a,apply(a,Settings()))

@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "TIFF (16-bit)"])
def test_exports(fmt):
    a=example()
    data, ext, mime=encode(a,fmt)
    if fmt=="TIFF (16-bit)":
        x=tifffile.imread(io.BytesIO(data))
        assert x.dtype==np.uint16 and x.shape==a.shape
        with tifffile.TiffFile(io.BytesIO(data)) as f:
            assert 34675 in f.pages[0].tags
    else:
        assert Image.open(io.BytesIO(data)).size==(120,90)

def test_split_edges():
    a=example(); b=1-a
    assert np.array_equal(split_view(a,b,0),np.rint(b*255).astype(np.uint8))
    assert np.array_equal(split_view(a,b,100),np.rint(a*255).astype(np.uint8))

def test_auto_and_higlights():
    a=np.full((64,64,3),[.8,.9,.95],dtype=np.float32)
    b=apply(a,Settings(recovery=100))
    assert np.all(b[...,0]<=b[...,1])
    c=apply(a,automatic_settings(statistics(a)))
    assert np.isfinite(c).all()

def test_gpr_cli_contract(tmp_path):
    exe=tmp_path/"mock_converter"
    exe.write_text("#!/bin/sh\ncp \"$2\" \"$4\"\n")
    exe.chmod(0o755)
    src=tmp_path/"in.gpr"; dst=tmp_path/"out.dng"
    src.write_bytes(b"fake")
    convert_gpr(src,dst,str(exe))
    assert dst.read_bytes()==b"fake"

def test_no_converter(tmp_path):
    with pytest.raises(RuntimeError, match="gpr_tools not found"):
        convert_gpr(tmp_path/"in.gpr",tmp_path/"out.dng",str(tmp_path/"missing"))

def test_webp_decode_and_strong_grade():
    a = example()
    buf = io.BytesIO()
    Image.fromarray(np.rint(a*255).astype(np.uint8)).save(buf, format="WEBP")
    data = decode(buf.getvalue(), "test.webp")
    b = apply(data, PRESETS["Cinematic Blue — Strong"])
    c = apply(data, PRESETS["Tropical Turquoise — Strong"])
    assert b.shape == c.shape == data.shape
    assert np.mean(np.abs(b-data)) > .01
    assert np.mean(np.abs(b-c)) > .005

def test_batch_with_partial_failure():
    from engine import export_batch
    import zipfile
    a=example()
    data,*_=encode(a,"PNG")
    progress=[]
    payload,done,errors=export_batch([("test.png",data),("bad.png",b"bad"),("test.png",data)],
        PRESETS["Natural Ocean"],"JPEG",auto=True,progress=lambda i,n:progress.append((i,n)))
    assert done==2 and len(errors)==1 and progress[-1]==(3,3)
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        assert set(z.namelist())=={"001_test_edited.jpg","003_test_edited.jpg","settings.json","export_errors.txt"}
        for n in z.namelist():
            if n.endswith(".jpg"): assert Image.open(io.BytesIO(z.read(n))).size==(120,90)

def test_tiff_16bit_roundtrip():
    a=example()
    data,*_=encode(a,"TIFF (16-bit)")
    assert np.max(np.abs(decode(data,"test.tiff")-a))<1e-4
