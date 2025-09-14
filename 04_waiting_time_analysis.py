from pydub import AudioSegment
import voice_activity_detection

file_path = 'audio2.wav'
audio_segment = AudioSegment.from_wav(file_path)
total_audio_time = len(audio_segment) / 1000.0
print(total_audio_time)

# segments_folder = 'segmented_audio'

print(voice_activity_detection.calculate_total_segment_duration())
print("ok")