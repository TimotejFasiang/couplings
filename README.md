## Inference (ready to run)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
./find_couplings path/to/img.jpg [more_imgs ...]
```

Flags:
- `--debug-save-vis DIR` Write an overlay image (bbox + x-line) per
  input into `DIR`.

## Approach

Detector: **YOLO11n** fine-tuned on the provided images.

- **5-seed ensemble, median aggregation:** Five yolo11n models trained with different random seeds. At inference, the median of their five x-predictions is taken.
- **Adaptive right/left-edge mirror at inference:** When the ensemble
  bbox touches an image edge (`bbox_x2/W ≥ 0.98` or
  `bbox_x1/W ≤ 0.02`), the image is re-predicted with a small mirrored
  extension on that side, giving the detector extra visual context past
  the real edge of the image. Mirror fraction is adapted to bbox width (narrower
  bbox → more mirror, floor at 4%).
- Training uses 832-px inputs, cosine LR schedule, 200 epochs with
  early stopping at patience 30, Location-A × 6 oversampling, per-bucket
  weighting capped at 2×.


### Augmentations                                                                               
                                                                                                                                          
  Geometric:                                                                                                                                
  - fliplr: 0.5 (50% horizontal flip)                                                            
  - flipud: 0.0 (no vertical flip)                                                                                                          
  - degrees: 3.0 (±3° random rotation)
  - translate: 0.08 (±8% translation in both x/y)                                                                                           
  - scale: 0.15 (±15% zoom)                                                                                                                 
  - shear: 0.0                                                                                                                              
  - perspective: 0.0                                                                                                                        
                                                                                                                                            
  Color (images are grayscale-replicated-to-3ch, so only value channel matters):                                                          
  - hsv_h: 0.0 (hue jitter)                                                                                           
  - hsv_s: 0.1 (saturation jitter)                                                                                             
  - hsv_v: 0.25 (±25% value/brightness jitter)
                                                                                                                                            
  Data preprocessing                                                                                                                        
                                                                                                                                            
  - Grayscale → 3-channel replication: images loaded as grayscale via cv2.IMREAD_GRAYSCALE, then stacked to (H, W, 3) so the COCO-pretrained
   3-channel backbone consumes them.                                                                                                      
  - No CLAHE                                                     
                                                                                                                                            
  Custom sampling                                                                        
                                                                                                                                            
  - Location-A oversampling: each Location_A image is duplicated ×6 in the staging dir (14 images → 84 training samples).                   
  - Per-bucket weighting: on top of Location-A ×6, each image is further multiplied by min(2.0, sqrt(max_bucket_count / this_bucket_count)).
   Combined effect: rare buckets see their images up to 12× more than common ones.                                                          
  - "Bucket" = (location, primary_case, lighting, secondary_case) composite tag, e.g., location_b__normal__mixed.                         
  - Implementation: oversampling done by physically creating N copies of the symlink (__rep0, __rep1, …) in the staging dir, so Ultralytics'
   dataloader sees them as independent samples.       



Evaluated with group-aware 4-fold CV (never-seen val predictions).

| metric | value |
|---|---|
| mean absolute error (x) | 13 px (~0.6% of img width) |
| p95 | 36 px (~1.8%) |
| max | 92 px (~4.5%) |
| within 40 px (~2%) | 96% of images |
| within 80 px (~4%) | 98% of images |

## Re-training

**THE MODEL IS ALREADY TRAINED FOR YOU**

If you want to retrain for some reason, the labelled data is pre-processed and bundled at
`data/processed_original/` (images + YOLO-format labels + `metadata.csv`)
with pre-computed group-aware 4-fold CV splits at `data/splits_original/`.
To retrain all 5 production models on the full 101-image set:

```bash
python train_production_ensemble.py
```

Produces `models/production/seed_{42,123,7,99,31}/best.pt` (one per seed).
Each seed trains for up to 200 epochs with patience=30; Ultralytics early
stopping usually kicks in around epoch 60–90.

Training time:
- My RTX 5070 Ti mobile: 12 min.
- Your GTX 1070: ~45–50 min total (Possibility of hitting CUDA OOM error due to vram or AMP error due to older architecture)

For a single-model training (for debugging or faster iteration):

```bash
python train_single_model.py \
    --split data/splits_original/fold_0.yaml \
    --output /tmp/single_test \
    --model yolo11n.pt \
    --epochs 200 --patience 30 --batch 8 --imgsz 832
```

## How I would push accuracy further

1. More data. Even with tons of augmentations and a tiny model like the one I used, a few images will never be enough for this to work at 100%. For example, there are 2 images where the chassis of one of the railcars is much further from the coupling than on the other side, which causes a poor detection. 2 images is not enough to fix that.
2. The next biggest problem are the images where part of the railcar chassis is cutoff on the side of the image. I sort of fixed this by creating a small mirror of the image on the affected side, which dramatically helped the detector, but given more data it would be easy to train a classifier to check whether the chassis is cutoff and train a different detector for that scenario.
3. Many many improvements could be made in preprocessing. I don't know what the other camera locations look like, but given the two locations I have seen, straightening out the image based on the railtrack is a simple example which would bring better results.
4. **Different Architectures and models or detection zones**

   1. Using SAM to segment the railcars from the rest of the image(Basic testing shows good results), and only on the segmented image training a detector model.
   2. Predict the left wheel-truck centre and the right wheel-truck centre as two keypoints instead of one like I currently am. More robust to asymmetric occlusion than the current
      single-bbox approach. This would switch YOLO detection for YOLO-pose.
5. So many other things to test, just requires time and imagination.