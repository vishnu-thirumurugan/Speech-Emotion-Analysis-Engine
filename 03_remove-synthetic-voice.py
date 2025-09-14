import os
from transformers import pipeline

# Initialize the pipeline
pipe = pipeline("audio-classification", model="MIT/ast-finetuned-audioset-10-10-0.4593")

# Directory containing the audio files
audio_dir = 'segmented_audio'

# Labels to check for with a score greater than 0.2
labels_to_check = ['Speech synthesizer', 'Busy signal', 'Telephone', 'Dial tone', 'Gasp', 'Ping']

# Iterate over all files in the directory and classify each one
for file_name in os.listdir(audio_dir):
    if file_name.endswith('.wav'):
        file_path = os.path.join(audio_dir, file_name)
        result = pipe(file_path)
        print(f"Classification result for {file_name}: {result[:4]}")  # Only consider the first four labels
        
        # Check if any of the specified labels are present in the first four results
        for item in result[:4]:
            if item['label'] in labels_to_check:
                # Delete the file
                os.remove(file_path)
                print(f"Deleted {file_name} due to '{item['label']}' label with score {item['score']}")
                break
