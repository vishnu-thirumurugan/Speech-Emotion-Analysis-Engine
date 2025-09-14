# -*- coding: utf-8 -*-
"""
Created on Mon Oct 21 16:11:10 2024

@author: VISHNUKT
"""

    
    
def consolidate_speaker_segments(diarization):
    ''' storing the start, end time of individual speakers'''
    consolidated_segments = []
    current_speaker = None
    segment_start = None

    for turn, _, speaker in diarization.itertracks(yield_label = True):
        if speaker != current_speaker:
            if current_speaker is not None:
                consolidated_segments.append((current_speaker, segment_start, turn.start))
            current_speaker = speaker
            segment_start = turn.start
        segment_end = turn.end

    if current_speaker is not None:
        consolidated_segments.append((current_speaker, segment_start, segment_end))
    return consolidated_segments




import os
from pydub import AudioSegment

def split_audio_segments(audio_file, segments, output_dir='segmented_audio'):
    ''' Split audio based on consolidation and rename it '''
    # Ensure the output directory exists
    os.makedirs(output_dir, exist_ok=True)

    # Check if the output directory is empty
    if os.listdir(output_dir):
        # Clear the directory if it is not empty
        for file in os.listdir(output_dir):
            file_path = os.path.join(output_dir, file)
            if os.path.isfile(file_path):
                os.unlink(file_path)
            elif os.path.isdir(file_path):
                os.rmdir(file_path)
        print(f"The directory '{output_dir}' was not empty and has been cleared.")

    # Load the audio file
    audio = AudioSegment.from_file(audio_file)

    # Iterate over the segments and export each one
    for idx, (speaker, start, end) in enumerate(segments):
        # Calculate start and end in milliseconds
        start_ms = start * 1000
        end_ms = end * 1000

        # Extract the segment
        segment = audio[start_ms:end_ms]

        # Create the output file name
        speaker_label = speaker.split('_')[-1]  # Get speaker identifier
        output_file = os.path.join(output_dir, f"{idx:02d}_SPEAKER{speaker_label}_START{start:.0f}_STOP{end:.0f}.mp3")

        # Export the segment
        segment.export(output_file, format="mp3")
        print(f"Exported {output_file}")



        

