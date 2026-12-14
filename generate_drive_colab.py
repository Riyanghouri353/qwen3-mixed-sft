"""Generate one rgstyle test image in Colab, save to Drive. Prints path only."""
import os, subprocess, sys
subprocess.run([sys.executable,"-m","pip","install","-q","diffusers","transformers<5","accelerate","peft","safetensors"],check=True)
import torch
from diffusers import StableDiffusionPipeline
from datetime import datetime, timezone
prompt=os.environ.get("PROMPT","rgstyle, portrait, studio light, detailed face, high quality")
negative=os.environ.get("NEGATIVE_PROMPT","blurry, low quality, deformed face, bad face, distorted face, asymmetrical eyes, bad anatomy")
steps=int(os.environ.get("STEPS","30")); guidance=float(os.environ.get("GUIDANCE","7.5")); seed=int(os.environ.get("SEED","42"))
strength=float(os.environ.get("LORA_STRENGTH","0.8"))
lora=os.environ.get("LORA_PATH","/content/drive/MyDrive/rg-image-lora-65/pytorch_lora_weights.safetensors")
pipe=StableDiffusionPipeline.from_pretrained("stable-diffusion-v1-5/stable-diffusion-v1-5",torch_dtype=torch.float16,safety_checker=None)
pipe.load_lora_weights(os.path.dirname(lora),weight_name=os.path.basename(lora))
pipe.to("cuda")
try: pipe.set_adapters(["default"],adapter_weights=[strength])
except Exception: pass
img=pipe(prompt=prompt,negative_prompt=negative,num_inference_steps=steps,guidance_scale=guidance,width=512,height=512,generator=torch.Generator(device="cuda").manual_seed(seed)).images[0]
outdir="/content/drive/MyDrive/rg-test-images"; os.makedirs(outdir,exist_ok=True)
stamp=datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
path=f"{outdir}/rgstyle-test-{stamp}-seed{seed}.png"; img.save(path)
print(f"DONE saved {path}",flush=True)
