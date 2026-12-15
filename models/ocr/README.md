# Text reader models (RapidOCR 3.9.2 defaults)

The three ONNX files the reader's OCR uses, as RapidOCR 3.9.2 downloads them from modelscope.cn on first use. They are
kept here so that a new PC needs no download (that host was not reachable from the lab network on 15 Dec 2026).
`kit/ocr_models.py` copies them into the installed `rapidocr` package (`kit/check_kit.py` and `kit/vision_api.py` call
it); RapidOCR then finds them as already downloaded.

| File | Model | SHA-256 |
| --- | --- | --- |
| `PP-OCRv6_det_small.onnx` | PP-OCRv6 small text detection | `090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f` |
| `PP-OCRv6_rec_small.onnx` | PP-OCRv6 small text recognition | `6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884` |
| `ch_ppocr_mobile_v2.0_cls_mobile.onnx` | PP-OCR text direction classifier | `e47acedf663230f8863ff1ab0e64dd2d82b838fceb5957146dab185a89d6215c` |

Source: PaddleOCR (PaddlePaddle) models converted to ONNX by RapidAI / RapidOCR, both Apache License 2.0
(<https://github.com/PaddlePaddle/PaddleOCR>, <https://github.com/RapidAI/RapidOCR>). Not changed.
