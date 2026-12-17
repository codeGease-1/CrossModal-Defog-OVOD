Run python paper_assets/plot_fig4_qualitative.py with Matplotlib, Pillow and NumPy.
The separate render_fig4.py is for cloud extraction only.

Post-hoc illustrations selected on outcomes. RRSHID cluster 4 belongs to the
scene-disjoint test despite the original train path. Of 71 moderate/thick pairs
with prior gap <=0.18 dB, require RGB-KD gain 0.5 to 1.2 dB, mean input channel
SD >=0.05 (added after the first preview for visibility), and archived RGB-KD
agreement within 0.002 dB. Three candidates remained. Minimize max external gap
plus prior gap plus 0.3 times distance from 0.85 dB gain. Metrics before PNG rounding.

HazyDet uses archived clear detector CUDA NMS predictions, confidence >=0.25,
descending-score same-class one-to-one matching at IoU >=0.50. 32 candidates
with 8 to 20 GT, near widescreen aspect and fewer errors than at least one
external model. Prefer fewer errors than both, counts distinct from direct,
near 16:9, close to 14 GT, low grayscale SD, then image ID. Images show the
unpadded detector input. A frame cannot establish the cause of a missed detection.
