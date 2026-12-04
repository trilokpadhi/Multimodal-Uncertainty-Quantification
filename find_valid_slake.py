import pickle
import os

# Find the 2 files with valid confidence
base_dir = '/staging/users/tpadhi1/Multimodal-Uncertainty-Quantification/outputs_feb_25/llava_med_baseline_cot_slake/all_results'

valid_files = []
files = sorted([f for f in os.listdir(base_dir) if f.endswith('.pkl')])

for file in files:  # Check ALL files
    path = os.path.join(base_dir, file)
    
    try:
        with open(path, 'rb') as f:
            data = pickle.load(f)
        
        if 'response_0' in data:
            r0 = data['response_0']
            conf = r0.get('verbalized_confidence')
            
            if conf is not None and conf >= 0:
                valid_files.append((file, conf, r0.get('decoded_outputs', '')[:300]))
                print(f"\n✓ {file}")
                print(f"  Confidence: {conf}")
                print(f"  Output: {r0.get('decoded_outputs', '')[:200]}")
                
    except Exception as e:
        pass

print(f"\n\nTotal valid files found in first 50: {len(valid_files)}")
