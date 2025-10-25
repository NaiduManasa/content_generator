# ml_scripts/svd_video_gen.py
import sys
import os
import torch
import random
from diffusers import StableDiffusionPipeline, StableVideoDiffusionPipeline
from diffusers.utils import export_to_video
from PIL import Image

def generate_svd_video(prompt, content_id):
    """
    Generates an image using Stable Diffusion, optionally using a specific seed for consistency.
    The function prints the final file path and the seed used to stdout.
    """
    
    # --- 1. Seed Determination (Using a random seed for the base image) ---
    final_seed = random.randint(1, 1000000000) 
    torch.manual_seed(final_seed)
    
    # 2. Load the Stable Diffusion Model
    try:
        pipeline = StableDiffusionPipeline.from_pretrained("runwayml/stable-diffusion-v1-5", torch_dtype=torch.float16)
        svd_pipeline = StableVideoDiffusionPipeline.from_pretrained(
            "stabilityai/stable-video-diffusion-img2vid-xt",
            torch_dtype=torch.float16,
            variant="fp16"
        )
    except Exception as e:
        sys.stderr.write(f"Error loading models: {e}\n")
        sys.exit(1)

    # 3. Move pipeline to CUDA GPU (For Faster Generation)
    device = "cpu"
    try:
        if torch.cuda.is_available():
            device = "cuda"
            sys.stderr.write("Using NVIDIA CUDA GPU for generation. EXPECT FASTER SPEED!\n")
        pipeline.to(device)
        svd_pipeline.to(device)
    except Exception as e:
        sys.stderr.write(f"Error with CUDA configuration: {e}\nFalling back to CPU (VERY SLOW).\n")
        pipeline.to("cpu")
        svd_pipeline.to("cpu")


    try:
        negative_prompt = "blurry, low quality, bad anatomy, ugly, disfigured, poorly drawn face, static"
        generator_base_img = torch.Generator(device).manual_seed(final_seed)
        
        # --- PHASE 1: Generate High-Clarity Starting Image ---
        starting_image = pipeline(
            prompt,
            negative_prompt=negative_prompt,
            num_inference_steps=30,  # Increased steps for CLARITY and detail
            guidance_scale=10,
            generator=generator_base_img
        ).images[0]
        
        # --- PHASE 2: Animate with Tuned Parameters ---
        
        # Increased frames for smoother motion
        NUM_FRAMES = 40
        
        # Increased Motion Bucket slightly for more noticeable "moments"
        MOTION_BUCKET = 100
        
        # Increased Noise Augmentation slightly to allow more SVD-driven motion/changes
        NOISE_AUG_STRENGTH = 0.01
        
        video_frames = svd_pipeline(
            starting_image,
            num_frames=NUM_FRAMES,
            decode_chunk_size=8,
            motion_bucket_id=MOTION_BUCKET, 
            noise_aug_strength=NOISE_AUG_STRENGTH 
        ).frames[0]
    except Exception as e:
        sys.stderr.write(f"Error during video generation: {e}\n")
        sys.exit(1)
        
    # 4. Save the Video
    output_dir = os.path.join(os.path.dirname(__file__), '..', 'storage', 'videos')
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    output_filename = f"video_{content_id}.mp4"
    output_path = os.path.join(output_dir, output_filename)
    relative_path = f"storage/videos/{output_filename}"
    
    try:
        export_to_video(video_frames, output_path)
        
        # Print the relative path to stdout for Node.js
        print(relative_path)
        
    except Exception as e:
        sys.stderr.write(f"Error saving video: {e}\n")
        sys.exit(1)


if __name__ == "__main__":
    if len(sys.argv) > 2:
        prompt_arg = sys.argv[1]
        content_id_arg = sys.argv[2]
        generate_svd_video(prompt_arg, content_id_arg)
        
    else:
        sys.stderr.write("Usage: python svd_video_gen.py <prompt> <content_id>\n")
        sys.exit(1)
        
        
        
 