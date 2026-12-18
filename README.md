# HDR Fusion for Harsh Light

Merges three to five exposures of one scene into a single picture with detail in both sun and shade. Linearisation, weighted merge, ghost removal and local tone mapping are written out step by step. Exposure times come from EXIF or are estimated from the pixels.

![demo](demo.gif)

## Result

Usable pixels 81.3% in the best single photo, 98.5% after merging · 18.4 stops of range · ghost error cut from 2.414 to 0.548

## How to run

Needs Python 3.12 or newer.

```bash
git clone https://github.com/WorthySkill/hdr-fusion
cd hdr-fusion
pip install -r requirements.txt
python main.py merge samples/arch_1.jpg samples/arch_2.jpg samples/arch_3.jpg samples/arch_4.jpg
python main.py eval
```

## Files

| File | Purpose |
|---|---|
| `hdr.py` | linearise, merge, ghost removal, tone mapping |
| `main.py` | command line and evaluation |
| `utils.py` | image, GIF and results helpers |
| `results.json` | every number quoted above, written by the code |

## Data

Two real brackets from OpenCV's [HDR test data](https://github.com/opencv/opencv_extra/tree/4.x/testdata/cv/hdr/exposures). Each dataset belongs to its authors; check their terms before reusing it.

## Limits

- Estimating exposure from pixels is rough (about 1.26 stops off on the church set), so keep the EXIF data in your files.
- A 2.2 gamma is assumed; a measured camera response curve would be more exact.

<!-- reflection -->

## What I learned

Pixel values are not proportional to light, so averaging photos before undoing the gamma gives the wrong answer. Guessing exposure times from the pixels was also rougher than I expected, so EXIF data is worth keeping.
<!-- /reflection -->

## Built with

Python · OpenCV · NumPy. CSE381 Computer Vision, MSA University.
