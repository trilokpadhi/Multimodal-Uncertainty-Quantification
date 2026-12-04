import pickle
import os

# Check a few files
base_dir = '/staging/users/tpadhi1/Multimodal-Uncertainty-Quantification/outputs_feb_25/llava_med_baseline_cot_slake/all_results'

files_to_check = [
    'explanations_baseline_cot_xml_slake_test_0_0.pkl',
    'explanations_baseline_cot_xml_slake_test_0_1.pkl', 
    'explanations_baseline_cot_xml_slake_test_0_2.pkl',
]

for file in files_to_check:
    path = os.path.join(base_dir, file)
    print(f"\n{'='*60}")
    print(f"File: {file}")
    print('='*60)
    
    try:
        with open(path, 'rb') as f:
            data = pickle.load(f)
        
        if 'response_0' in data:
            r0 = data['response_0']
            conf = r0.get('verbalized_confidence')
            parsing = r0.get('parsing_successful')
            output = r0.get('decoded_outputs', '')
            
            print(f"Confidence: {conf}")
            print(f"Parsing successful: {parsing}")
            print(f"\nFirst 400 chars of output:")
            print(output[:400])
            print(f"\nLast 200 chars of output:")
            print(output[-200:])
        else:
            print("No response_0 found!")
            
    except Exception as e:
        print(f"Error: {e}")
