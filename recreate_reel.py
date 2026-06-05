import cv2
import numpy as np
import json
import os
import math
import subprocess

def load_cube_lut(lut_path):
    print(f"Loading 3D LUT from {lut_path}...")
    lut_data = []
    lut_size = 0
    with open(lut_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("LUT_3D_SIZE"):
                lut_size = int(line.split()[1])
                continue
            parts = line.split()
            if len(parts) == 3:
                r_out, g_out, b_out = map(float, parts)
                # Cube stores in RGB order. OpenCV uses BGR order.
                # So we store as BGR
                lut_data.append([b_out, g_out, r_out])
                
    lut = np.array(lut_data, dtype=np.float32).reshape((lut_size, lut_size, lut_size, 3))
    return lut

def apply_color_grading(frame, lut):
    # Normalize frame to [0, 1] range for LUT interpolation
    img = frame.astype(np.float32) / 255.0
    
    # Apply 3D LUT using vectorized trilinear interpolation
    lut_size = lut.shape[0]
    scaled_img = img * (lut_size - 1)
    
    # Coordinate grids
    # BGR format in OpenCV:
    # img[..., 0] is Blue (corresponds to third LUT dimension, x)
    # img[..., 1] is Green (corresponds to second LUT dimension, y)
    # img[..., 2] is Red (corresponds to first LUT dimension, z)
    z0 = np.floor(scaled_img[..., 2]).astype(np.int32)
    z1 = np.minimum(z0 + 1, lut_size - 1)
    z0 = np.maximum(0, np.minimum(z0, lut_size - 1))
    
    y0 = np.floor(scaled_img[..., 1]).astype(np.int32)
    y1 = np.minimum(y0 + 1, lut_size - 1)
    y0 = np.maximum(0, np.minimum(y0, lut_size - 1))
    
    x0 = np.floor(scaled_img[..., 0]).astype(np.int32)
    x1 = np.minimum(x0 + 1, lut_size - 1)
    x0 = np.maximum(0, np.minimum(x0, lut_size - 1))
    
    # Interpolation weights
    wz = np.expand_dims(scaled_img[..., 2] - z0, axis=-1)
    wy = np.expand_dims(scaled_img[..., 1] - y0, axis=-1)
    wx = np.expand_dims(scaled_img[..., 0] - x0, axis=-1)
    
    # Gather corner values
    c000 = lut[z0, y0, x0]
    c100 = lut[z1, y0, x0]
    c010 = lut[z0, y1, x0]
    c001 = lut[z0, y0, x1]
    c110 = lut[z1, y1, x0]
    c101 = lut[z1, y0, x1]
    c011 = lut[z0, y1, x1]
    c111 = lut[z1, y1, x1]
    
    # Trilinear interpolation along Z (Red), Y (Green), X (Blue)
    c00 = c000 * (1 - wz) + c100 * wz
    c10 = c010 * (1 - wz) + c110 * wz
    c01 = c001 * (1 - wz) + c101 * wz
    c11 = c011 * (1 - wz) + c111 * wz
    
    c0 = c00 * (1 - wy) + c10 * wy
    c1 = c01 * (1 - wy) + c11 * wy
    
    graded = c0 * (1 - wx) + c1 * wx
    
    # Scale back to 0-255 and convert to uint8
    frame_graded = np.clip(graded * 255.0, 0, 255).astype(np.uint8)
    
    # Apply subtle vignette
    rows, cols = frame_graded.shape[:2]
    X = np.linspace(-1, 1, cols)
    Y = np.linspace(-1, 1, rows)
    X_grid, Y_grid = np.meshgrid(X, Y)
    dist = np.sqrt(X_grid**2 + Y_grid**2)
    vignette = 1.0 - 0.24 * dist
    vignette = np.clip(vignette, 0, 1)
    frame_graded = (frame_graded * vignette[:, :, np.newaxis]).astype(np.uint8)
    
    return frame_graded

def crop_and_resize(frame, target_w=1080, target_h=1920, zoom_factor=1.0, pan_x=0.0, tilt_y=0.0, resize=True):
    H, W = frame.shape[:2]
    
    # Base crop size to maintain 9:16 aspect ratio in landscape
    # Height is the constraint, width is scaled to 9/16 of height
    w_crop = int(H * (9.0 / 16.0))
    h_crop = H
    
    # Apply additional zoom factor
    w_crop_z = int(w_crop / zoom_factor)
    h_crop_z = int(h_crop / zoom_factor)
    
    # Base center
    cx = W // 2
    cy = H // 2
    
    # Horizontal headroom for panning
    max_dx = (W - w_crop_z) // 2
    # Vertical headroom for tilting
    max_dy = (H - h_crop_z) // 2
    
    # Compute panning offsets
    dx = int(pan_x * max_dx) if max_dx > 0 else 0
    dy = int(tilt_y * max_dy) if max_dy > 0 else 0
    
    # Crop boundaries
    x1 = max(0, cx + dx - w_crop_z // 2)
    y1 = max(0, cy + dy - h_crop_z // 2)
    x2 = min(W, x1 + w_crop_z)
    y2 = min(H, y1 + h_crop_z)
    
    cropped = frame[y1:y2, x1:x2]
    if resize:
        return cv2.resize(cropped, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
    return cropped

def get_speed_ramped_indices(num_source_frames, num_target_frames, ramp_type):
    indices = []
    for k in range(num_target_frames):
        t = k / max(1, num_target_frames - 1)
        
        if ramp_type == "fast_to_slow":
            # High speed at start, slow at end
            p = t ** 0.5
        elif ramp_type == "slow_to_fast":
            # Slow at start, fast at end
            p = t ** 2.0
        elif ramp_type == "slow_fast_slow":
            # Hermite/Sine transition: slow-fast-slow
            p = t - math.sin(2 * math.pi * t) / (2 * math.pi)
        else:
            # Linear / none
            p = t
            
        src_idx = int(p * (num_source_frames - 1))
        src_idx = max(0, min(num_source_frames - 1, src_idx))
        indices.append(src_idx)
    return indices

def process_single_shot(m, lut, target_fps=30):
    clip_name = m["mapped_clip"]
    video_path = f"c:/Users/harsh/OneDrive/Desktop/real estate videos/{clip_name}.mp4"
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error opening {video_path}")
        return []
        
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    # Load all frames of the raw shot
    raw_start_f = int(m["mapped_start_time"] * fps)
    raw_end_f = int(m["mapped_end_time"] * fps)
    num_raw_frames = raw_end_f - raw_start_f
    
    # Seek to start frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, raw_start_f)
    
    raw_frames = []
    for _ in range(num_raw_frames):
        ret, frame = cap.read()
        if not ret:
            break
        raw_frames.append(frame)
    cap.release()
    
    if not raw_frames:
        print(f"Warning: No frames read for {clip_name} Shot {m['mapped_shot_index']}")
        return []
        
    # Reverse frame order if motion direction is opposite
    # E.g. reference is pan_left but raw is pan_right
    ref_motion = m["ref_motion"]
    raw_motion = m["mapped_motion"]
    
    if (ref_motion == "pan_left" and raw_motion == "pan_right") or \
       (ref_motion == "pan_right" and raw_motion == "pan_left") or \
       (ref_motion == "tilt_up" and raw_motion == "tilt_down") or \
       (ref_motion == "tilt_down" and raw_motion == "tilt_up") or \
       (ref_motion == "zoom_in" and raw_motion == "zoom_out") or \
       (ref_motion == "zoom_out" and raw_motion == "zoom_in"):
        print(f"Reversing shot direction to match motion: {raw_motion} -> {ref_motion}")
        raw_frames.reverse()
        
    # Target frames count in output
    target_frames_count = round(m["ref_duration"] * target_fps)
    
    # Calculate speed ramp sampling indices
    sample_indices = get_speed_ramped_indices(len(raw_frames), target_frames_count, m["ref_speed_ramp"])
    
    processed_frames = []
    
    # Check if we need to apply digital panning or tilting
    # E.g. if the raw footage is static but ref motion is pan or tilt
    # Or if we want to add extra dynamic motion to match the reference flow
    need_digital_pan = (ref_motion in ["pan_left", "pan_right"]) and (raw_motion not in ["pan_left", "pan_right"])
    need_digital_tilt = (ref_motion in ["tilt_up", "tilt_down"]) and (raw_motion not in ["tilt_up", "tilt_down"])
    
    for i, src_idx in enumerate(sample_indices):
        frame = raw_frames[src_idx]
        t = i / max(1, target_frames_count - 1)
        
        # Default parameters
        zoom = 1.0
        pan = 0.0
        tilt = 0.0
        
        # 1. Apply digital pan if needed
        if need_digital_pan:
            # pan from -1.0 to 1.0 or 1.0 to -1.0
            if ref_motion == "pan_right":
                pan = -1.0 + 2.0 * t
            else:
                pan = 1.0 - 2.0 * t
                
        # 2. Apply digital tilt if needed
        # We need a slight zoom to create vertical headroom
        if need_digital_tilt:
            zoom = 1.25
            if ref_motion == "tilt_down":
                tilt = -1.0 + 2.0 * t
            else:
                tilt = 1.0 - 2.0 * t
                
        # 3. Dynamic scale / zoom-in/out effects matching reference speed
        # Shot 1 has high zoom_out flow, Shot 5 has high zoom_out flow, etc.
        if ref_motion == "zoom_in":
            zoom = 1.0 + 0.3 * t
        elif ref_motion == "zoom_out":
            zoom = 1.3 - 0.3 * t
            
        # Crop at original resolution (do not upscale/resize yet)
        cropped_frame = crop_and_resize(frame, zoom_factor=zoom, pan_x=pan, tilt_y=tilt, resize=False)
        # Apply color grading on the smaller frame
        graded_frame = apply_color_grading(cropped_frame, lut)
        # Resize/upscale the graded frame to the target resolution
        final_frame = cv2.resize(graded_frame, (1080, 1920), interpolation=cv2.INTER_LANCZOS4)
        processed_frames.append(final_frame)
        
    return processed_frames

def apply_post_transitions(shot_frames, mapping, transition_len=8):
    print("Applying transitions using in-place replacement...")
    
    # First, flatten all frames and record the transition boundary indices
    flat_frames = []
    boundaries = []
    current_idx = 0
    
    for frames in shot_frames:
        flat_frames.extend(frames)
        current_idx += len(frames)
        boundaries.append(current_idx)
        
    # We have boundaries for Shot 1 to Shot N. 
    # The last boundary is the end of the video, so we ignore it.
    boundaries = boundaries[:-1]
    
    for i, boundary in enumerate(boundaries):
        transition_style = mapping[i]["ref_transition"]
        print(f"Transition between Shot {i+1} and Shot {i+2} at frame {boundary}: {transition_style}")
        
        if transition_style == "cut":
            # No blend, keep as is
            continue
            
        # Transition range
        half_len = transition_len // 2
        start_idx = boundary - half_len
        end_idx = boundary + half_len # exclusive
        
        # Ensure we don't go out of bounds
        if start_idx < 0 or end_idx > len(flat_frames):
            continue
            
        # Create the blended frames
        blended_frames = []
        for k in range(transition_len):
            t = k / max(1, transition_len - 1)
            
            # Source frames for blending
            # Frame A comes from Shot i (before boundary)
            # Frame B comes from Shot i+1 (after boundary)
            # To make it look like a smooth transition, we can take the frames at the corresponding offsets
            idx_a = start_idx + k
            idx_b = start_idx + k
            
            # Make sure we don't bleed into other shots if transition is wide
            idx_a = min(idx_a, boundary - 1)
            idx_b = max(idx_b, boundary)
            
            frame_a = flat_frames[idx_a]
            frame_b = flat_frames[idx_b]
            
            if transition_style == "zoom_transition":
                zoom_a = 1.0 + 0.3 * t
                zoom_b = 1.3 - 0.3 * t
                
                h, w = frame_a.shape[:2]
                
                wa = int(w / zoom_a)
                ha = int(h / zoom_a)
                xa = (w - wa) // 2
                ya = (h - ha) // 2
                frame_a_z = cv2.resize(frame_a[ya:ya+ha, xa:xa+wa], (w, h))
                
                wb = int(w / zoom_b)
                hb = int(h / zoom_b)
                xb = (w - wb) // 2
                yb = (h - hb) // 2
                frame_b_z = cv2.resize(frame_b[yb:yb+hb, xb:xb+wb], (w, h))
                
                blended = cv2.addWeighted(frame_a_z, 1.0 - t, frame_b_z, t, 0)
                
            elif transition_style in ["push_left", "push_right"]:
                h, w = frame_a.shape[:2]
                shift = int(w * t)
                blended = np.zeros_like(frame_a)
                if transition_style == "push_left":
                    blended[:, :w-shift] = frame_a[:, shift:]
                    blended[:, w-shift:] = frame_b[:, :shift]
                else:
                    blended[:, shift:] = frame_a[:, :w-shift]
                    blended[:, :shift] = frame_b[:, w-shift:]
                    
            elif transition_style in ["push_up", "push_down"]:
                h, w = frame_a.shape[:2]
                shift = int(h * t)
                blended = np.zeros_like(frame_a)
                if transition_style == "push_up":
                    blended[:h-shift, :] = frame_a[shift:, :]
                    blended[h-shift:, :] = frame_b[:shift, :]
                else:
                    blended[shift:, :] = frame_a[:h-shift, :]
                    blended[:shift, :] = frame_b[h-shift:, :]
                    
            elif transition_style == "motion_blur_transition":
                blur_strength = int(abs(math.sin(t * math.pi)) * 25)
                blur_strength = max(1, blur_strength | 1)
                blended = cv2.addWeighted(frame_a, 1.0 - t, frame_b, t, 0)
                blended = cv2.GaussianBlur(blended, (blur_strength, 1), 0)
                
            else:
                blended = cv2.addWeighted(frame_a, 1.0 - t, frame_b, t, 0)
                
            blended_frames.append(blended)
            
        # Replace in-place
        flat_frames[start_idx:end_idx] = blended_frames
        
    return flat_frames

def main():
    mapping_path = r"c:\Users\harsh\OneDrive\Desktop\real estate videos\shot_mapping.json"
    with open(mapping_path, "r") as f:
        mapping = json.load(f)
        
    target_fps = 30
    
    # Load 3D LUT
    lut_path = r"c:\Users\harsh\OneDrive\Desktop\real estate videos\luxury_real_estate.cube"
    lut = load_cube_lut(lut_path)
    
    # Process all shots individually
    all_shot_frames = []
    for m in mapping:
        print(f"\nProcessing Shot {m['ref_shot_index']}/24...")
        print(f"Mapping: {m['mapped_clip']} Shot {m['mapped_shot_index']} (Motion: {m['ref_motion']}, Speed Ramp: {m['ref_speed_ramp']})")
        frames = process_single_shot(m, lut, target_fps=target_fps)
        all_shot_frames.append(frames)
        
    # Apply transition crossfades
    final_frames = apply_post_transitions(all_shot_frames, mapping, transition_len=8)
    
    # Output raw video file
    output_dir = r"c:\Users\harsh\OneDrive\Desktop\real estate videos\output"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    temp_video = os.path.join(output_dir, "temp_recreated.mp4")
    
    # Write frames to video file
    print(f"\nWriting {len(final_frames)} frames to temporary video...")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(temp_video, fourcc, target_fps, (1080, 1920))
    
    for frame in final_frames:
        out.write(frame)
    out.release()
    
    print("Temporary video written successfully.")
    
    # Merge with original audio using FFmpeg
    final_output = os.path.join(output_dir, "recreated_reel.mp4")
    ref_audio = r"c:\Users\harsh\OneDrive\Desktop\real estate videos\refrence.mp4"
    
    print("\nMerging audio and exporting final video...")
    # FFmpeg command to copy audio from refrence.mp4 and combine with temp_recreated.mp4
    # -y to overwrite, -shortest to cut to shortest stream duration
    cmd = [
        "ffmpeg", "-y",
        "-i", temp_video,
        "-i", ref_audio,
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-shortest",
        final_output
    ]
    
    print(f"Running command: {' '.join(cmd)}")
    result = subprocess.run(cmd)
    
    if result.returncode == 0:
        print(f"Recreation complete! Final video saved to {final_output}")
        # Clean up temp file
        try:
            os.remove(temp_video)
            print("Cleaned up temporary video.")
        except Exception as e:
            print(f"Could not remove temp file: {e}")
    else:
        print("Error combining audio/video with FFmpeg.")

if __name__ == "__main__":
    main()
