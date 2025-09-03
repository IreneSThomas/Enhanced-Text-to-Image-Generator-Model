import gradio as gr
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer, pipeline
from diffusers import StableDiffusionPipeline
from PIL import Image
import numpy as np
import clip
import warnings
warnings.filterwarnings('ignore')

# Initialize your pipeline (simplified version)
class StoryToImagePipeline:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading models on {self.device}...")
        
        # Load text model
        self.text_pipeline = pipeline("text-generation", model="gpt2", device=0 if torch.cuda.is_available() else -1)
        
        # Load image model
        try:
            self.image_pipeline = StableDiffusionPipeline.from_pretrained(
                "runwayml/stable-diffusion-v1-5",
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                safety_checker=None,
                requires_safety_checker=False
            )
            if torch.cuda.is_available():
                self.image_pipeline = self.image_pipeline.to(self.device)
        except:
            self.image_pipeline = None
    
    def generate_story(self, prompt, max_length=200):
        story_starter = f"Once upon a time, {prompt}. "
        result = self.text_pipeline(story_starter, max_length=max_length, temperature=0.8, do_sample=True)
        story = result[0]['generated_text'].replace(story_starter, "").strip()
        return story
    
    def generate_image(self, story):
        if not self.image_pipeline:
            return None, "Image generation not available"
        
        try:
            # Create image prompt from story
            sentences = story.split('.')
            image_prompt = sentences[0][:100] + ", digital art, fantasy"
            
            result = self.image_pipeline(image_prompt, num_inference_steps=20)
            return result.images[0], image_prompt
        except:
            return None, "Image generation failed"
    
    def process_request(self, prompt, story_length, creativity):
        # Generate story
        story = self.generate_story(prompt, max_length=story_length)
        
        # Generate image
        image, image_prompt = self.generate_image(story)
        
        return story, image, image_prompt if image else "No image generated"

# Initialize pipeline
print("🚀 Loading Story-to-Image Pipeline...")
pipeline = StoryToImagePipeline()
print("✅ Pipeline ready!")

# Define the main function for Gradio
def process_request(prompt, story_length, creativity):
    if not prompt.strip():
        return "Please enter a valid prompt!", None, ""
    
    try:
        story, image, image_prompt = pipeline.process_request(prompt, story_length, creativity)
        return story, image, image_prompt
    except Exception as e:
        return f"Error: {str(e)}", None, ""

# Create Gradio Interface
with gr.Blocks(title="Enhanced Story-to-Image Pipeline") as demo:
    gr.Markdown("# 🎨 Enhanced Story-to-Image Generation")
    gr.Markdown("Transform any sentence into a complete story and a beautiful AI-generated image!")
    
    with gr.Row():
        with gr.Column():
            prompt_input = gr.Textbox(
                label="✨ Enter Your Sentence",
                placeholder="A magical dragon discovers a library of ancient spells...",
                lines=4
            )
            
            with gr.Accordion("⚙️ Advanced Settings", open=False):
                story_length = gr.Slider(
                    minimum=100,
                    maximum=300,
                    value=200,
                    step=25,
                    label="📖 Story Length"
                )
                creativity = gr.Slider(
                    minimum=0.3,
                    maximum=1.2,
                    value=0.8,
                    step=0.1,
                    label="🎭 Creativity Level"
                )
            
            generate_btn = gr.Button("🚀 Generate Story & Image", variant="primary")
        
        with gr.Column():
            story_output = gr.Textbox(
                label="📖 Generated Story",
                lines=10,
                interactive=False,
                show_copy_button=True
            )
    
    with gr.Row():
        with gr.Column():
            image_output = gr.Image(label="🖼️ Generated Image")
        
        with gr.Column():
            image_prompt_output = gr.Textbox(
                label="🎨 Image Prompt Used",
                lines=3,
                interactive=False
            )
    
    # Connect the button to the function
    generate_btn.click(
        fn=process_request,
        inputs=[prompt_input, story_length, creativity],
        outputs=[story_output, image_output, image_prompt_output]
    )
    
    # Add examples
    gr.Examples(
        examples=[
            "A wise owl teaches magic to young forest animals",
            "A brave robot explorer discovers crystal gardens on Mars",
            "An ancient wizard finds a talking cat in a bookshop"
        ],
        inputs=prompt_input
    )

# Launch the app
if __name__ == "__main__":
    demo.launch()
