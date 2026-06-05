import cv2
import json
import os
import subprocess

def run_ffprobe(cmd):
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode == 0:
        return result.stdout.strip()
    return None

def verify_output():
    file_path = r"c:\Users\harsh\OneDrive\Desktop\real estate videos\output\recreated_reel.mp4"
    ref_path = r"c:\Users\harsh\OneDrive\Desktop\real estate videos\refrence.mp4"
    
    print("=== Reel Verification ===")
    
    if not os.path.exists(file_path):
        print(f"FAIL: Output file does not exist: {file_path}")
        return False
        
    print(f"PASS: Output file exists at {file_path}")
    
    # Check dimensions
    cmd_width = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width", "-of", "csv=p=0", file_path]
    cmd_height = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=height", "-of", "csv=p=0", file_path]
    
    width = run_ffprobe(cmd_width)
    height = run_ffprobe(cmd_height)
    
    if width == "1080" and height == "1920":
        print(f"PASS: Dimensions are exactly 1080x1920 (vertical 9:16)")
    else:
        print(f"FAIL: Dimensions are {width}x{height}, expected 1080x1920")
        
    # Check duration
    cmd_dur = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", file_path]
    cmd_ref_dur = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", ref_path]
    
    dur = float(run_ffprobe(cmd_dur) or 0.0)
    ref_dur = float(run_ffprobe(cmd_ref_dur) or 0.0)
    
    print(f"Recreated Duration: {dur:.3f}s")
    print(f"Reference Duration: {ref_dur:.3f}s")
    
    if abs(dur - ref_dur) <= 0.2:
        print("PASS: Recreated duration matches reference duration within 0.2s tolerance")
    else:
        print("FAIL: Duration discrepancy too large")
        
    # Check audio presence
    cmd_audio = ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_name", "-of", "csv=p=0", file_path]
    audio_codec = run_ffprobe(cmd_audio)
    
    if audio_codec:
        print(f"PASS: Audio stream is present (codec: {audio_codec})")
    else:
        print("FAIL: No audio stream found in output file")
        
    # Check frame rate
    cmd_fps = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate", "-of", "csv=p=0", file_path]
    fps_str = run_ffprobe(cmd_fps)
    if "/" in fps_str:
        num, den = map(int, fps_str.split("/"))
        fps = num / den
    else:
        fps = float(fps_str or 0.0)
        
    print(f"Recreated Frame Rate: {fps:.3f} fps")
    if abs(fps - 30.0) <= 0.1:
        print("PASS: Frame rate is 30.0 fps")
    else:
        print("WARNING: Frame rate is not 30.0 fps")
        
    return True

if __name__ == "__main__":
    verify_output()
