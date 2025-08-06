import streamlit as st
import torch
from diffusers import Lumina2Pipeline
from PIL import Image
import io

@st.cache_resource(show_spinner="Loading Lumina2 model...")
def load_pipeline():
    pipe = Lumina2Pipeline.from_pretrained(
        "Alpha-VLLM/Lumina-Image-2.0",
        torch_dtype=torch.bfloat16
    )
    #pipe.enable_model_cpu_offload()  
    return pipe

st.set_page_config(page_title="Lumina2 Image Generator", layout="centered")

st.title("🖼️ Lumina2 Image Generator")
st.markdown("""
Enter a detailed prompt to generate a high-quality, photorealistic image using **Lumina Image 2.0** by Alpha-VLLM.
""")

pipe = load_pipeline()

with st.form("prompt_form"):
    prompt = st.text_area("Enter your prompt", value=(
        "A serene photograph capturing the golden reflection of the sun on a vast expanse of water. "
        "The sun is positioned at the top center, casting a brilliant, shimmering trail of light across the rippling surface. "
        "The water is textured with gentle waves, creating a rhythmic pattern that leads the eye towards the horizon. "
        "The entire scene is bathed in warm, golden hues, enhancing the tranquil and meditative atmosphere. "
        "High contrast, natural lighting, golden hour, photorealistic, expansive composition, reflective surface, peaceful, visually harmonious."
    ), height=200)

    submitted = st.form_submit_button("Generate Image")

if submitted:
    with st.spinner("Generating image... This may take a few moments."):
        image = pipe(
            prompt,
            height=1024,
            width=1024,
            guidance_scale=4.0,
            num_inference_steps=50,
            cfg_trunc_ratio=0.25,
            cfg_normalization=True,
            generator=torch.Generator("cpu").manual_seed(0)
        ).images[0]

        st.image(image, caption="🖼️ Generated Image", use_column_width=True)

        # Download option
        img_byte_arr = io.BytesIO()
        image.save(img_byte_arr, format='PNG')
        st.download_button(
            label="📥 Download Image",
            data=img_byte_arr.getvalue(),
            file_name="lumina_generated_image.png",
            mime="image/png"
        )
