DIGITLAB — FRONTEND ONLY
Copy templates/ and static/ into your Flask project.
Your Flask GET / route should render index.html.
Your POST /predict route receives JSON: {"image":"data:image/png;base64,..."}
Return JSON: {"prediction":7} (example; integer 0–9).
The image is 280 x 280, white strokes on black background.
You implement decoding, preprocessing to MNIST format, model loading and inference.
No backend or mock predictions are included.


TRY IT HERE:
https://digit-recogniser-yrxu.onrender.com/
