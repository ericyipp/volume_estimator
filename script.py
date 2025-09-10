import base64
import json
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
import torch
import openai
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
CLIP_LABELS = [
    "burger", "pizza", "french fries", "chicken nuggets", "noodles", "soup", "salad",
    "takeout box", "bento box", "foil tray", "plastic container", "paper bag",
    "drink cup", "sauce cup", "clamshell box", "wrapped sandwich", "sushi tray",
    "eco container", "plastic tray", "rice bowl"
]

class VolumeEstimator:
    def __init__(self, api_key: str):
        self.api_key = api_key

    def encode_image(self, image_path: str) -> str:
        with open(image_path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode()

    def classify_scene(self, image_path: str) -> str:
        image = Image.open(image_path).convert("RGB")
        inputs = clip_processor(text=CLIP_LABELS, images=image, return_tensors="pt", padding=True)
        with torch.no_grad():
            outputs = clip_model(**inputs)
            probs = outputs.logits_per_image.softmax(dim=1).squeeze()
        top_labels = sorted(zip(CLIP_LABELS, probs.tolist()), key=lambda x: x[1], reverse=True)[:3]
        return ", ".join([label for label, _ in top_labels])

    def build_prompt(self, labels: str, unit: str = "cm") -> str:
        return f"""
You are an expert in food packaging and volume estimation.

Image classification: {labels}

Task:
Estimate the **total volume** of all food containers visible in the image. This is meant to assess how much physical space the order will occupy for packaging, delivery, or storage.

Instructions:
1. Identify all distinct visible containers (e.g. takeout boxes, trays, cups, bowls, paper bags).
2. Estimate realistic dimensions of each container using:
   - Contextual size references (e.g. utensils, hands, trays, logos, patterns).
   - Visual cues (shape, proportions, number of compartments).
   - Conservative assumptions when parts of a container are obscured.
3. Avoid using fixed dimensions unless **clearly visible or inferable**.
   - Do **not default** to standard fast food box sizes unless obviously correct.
   - When unsure, **choose smaller, more compact estimates** over guesses.
4. Return each item’s dimensions and volume using simple geometry (box, cylinder, pouch).
5. Include a total volume for the entire order.

Tone:
- Think like a packaging/logistics analyst.
- Do **not inflate** volumes — containers must reasonably reflect what is visible.
- Use lower confidence scores for partially visible or ambiguous items.

Respond **only** in this strict JSON format (no markdown or extra commentary):

{{
  "items": [
    {{
      "description": "short container summary",
      "container_shape": "box/cylinder/unknown",
      "estimated_dimensions": {{
        "length": number,
        "width": number,
        "height": number,
        "radius": number,
        "unit": "{unit}"
      }},
      "volume": {{
        "value": number,
        "unit": "{unit}³"
      }},
      "confidence": "high/medium/low"
    }}
  ],
  "total_volume": {{
    "value": number,
    "unit": "{unit}³",
    "method": "sum of all visible container volumes using visual estimation"
  }},
  "assumptions": "summarize any visual context, inferred containers, or why dimensions were chosen conservatively"
}}
"""



    def ask_gpt(self, prompt: str, base64_image: str) -> dict:
        client = openai.OpenAI(api_key=self.api_key)

        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{base64_image}"
                            }
                        }
                    ]
                }
            ],
            max_tokens=500,
            temperature=0
        )

        reply = response.choices[0].message.content.strip()
        if reply.startswith("```json"):
            reply = reply.removeprefix("```json").removesuffix("```").strip()
        elif reply.startswith("```"):
            reply = reply.removeprefix("```").removesuffix("```").strip()

        try:
            return json.loads(reply)
        except json.JSONDecodeError:
            return {"raw_response": reply}


if __name__ == "__main__":
    #image_path = ""
    #openai api key= ""
    estimator = VolumeEstimator(api_key)
    labels = estimator.classify_scene(image_path)
    print(f"🔎 Detected: {labels}")

    prompt = estimator.build_prompt(labels)
    b64_image = estimator.encode_image(image_path)
    result = estimator.ask_gpt(prompt, b64_image)

    print("\n📦 Volume Estimate:")
    print(json.dumps(result, indent=2))

