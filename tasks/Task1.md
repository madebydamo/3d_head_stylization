### Task 1: Embed real-life face image in Panohead latent space

#### 1.1 Render PanoHead 3d heads
First I tried to run gen_videos.py from PanoHead that samples random latent vectors from the pretrained generator and renders them into a video, with optional interpolation and camera motion.

````
cd projects
# modify video path from run_pano_video.sh
sbatch ./sbatch/run_pano_video.sh
````

Result: outputs/pano.mp4

The output was a bit noisy in the background so I tried to run gen_videos_proj_withseg.py. This also requires a path to a latent vector that we already have from 3d_head_stylization.

````
cd projects
# modify video path from run_pano_seg.sh
sbatch ./sbatch/run_pano_seg.sh
````

Result: pano_seg.mp4

### 1.2 Embed real-life human space into PanoHead latent space using PTI
Now we will need a similar latent file from previous but custom for our image.
I try to make the projector_withseg.py script run using one example dataset (/outputs/testdata_img).
````
cd projects
sbatch ./sbatch/run_projector_withseg.sh
````
The outpus were saved in /outputs/pti_output.\
As you can see the results look very good, but we would need a processed dataset with out custom image as in the example
From what I understand the labels are some king of head poses + camera parameters. For our custom face image we would have to process them and compute those labels too./

So the next step would be to take a look on what steps they follow to obtain the dataset fromat from /outputs/testdata_img. I think they explain it in the ReadMe from PanoHead.
Some possible sources to look: /work/courses/digital_human/team4/projects/PanoHead/3DDFA_V2_cropping/cropping_guide.md


