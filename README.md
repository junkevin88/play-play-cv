# play-play-cv

Webcam hand and pose experiments in the browser (MediaPipe + Web Audio + canvas).

- **Air Strings**: pinch with both hands to pull out a string, swipe a fingertip through it to play (Karplus-Strong synthesis).
- **HUSS**: dab detector, ported from [zoeRam1/husshuss](https://github.com/zoeRam1/husshuss) (`dabs.js`, `sounds/`).

## Run

```
python -m http.server 8000
```
Open http://localhost:8000 and click Start camera. Needs a webcam and internet (models load from CDN).
