#!/usr/bin/env python3
"""
Verify VQA dataset setup before running experiments
"""

import os
import json
import glob

def check_files():
    print("="*80)
    print("VQA Dataset Setup Verification")
    print("="*80)
    
    # Check questions
    print("\n1. Checking Questions Files...")
    question_patterns = [
        './datasets_/VQA/v2/questions/v2_OpenEnded_mscoco_val2014_questions_*_*.json',
        './questions/v2_OpenEnded_mscoco_val2014_questions_*_*.json'
    ]
    
    questions_file = None
    for pattern in question_patterns:
        matches = glob.glob(pattern)
        if matches:
            questions_file = sorted(matches)[-1]
            print(f"   ✅ Found: {questions_file}")
            break
    
    if questions_file is None:
        print("   ❌ No filtered questions file found!")
        return False
    
    # Load and check questions
    with open(questions_file, 'r') as f:
        questions_data = json.load(f)
    
    num_questions = len(questions_data['questions'])
    print(f"   ✅ Contains {num_questions} questions")
    
    # Check annotations
    print("\n2. Checking Annotations Files...")
    annotation_patterns = [
        './datasets_/VQA/v2/annotations/v2_mscoco_val2014_annotations_*_*.json',
        './annotations/v2_mscoco_val2014_annotations_*_*.json'
    ]
    
    annotations_file = None
    for pattern in annotation_patterns:
        matches = glob.glob(pattern)
        if matches:
            annotations_file = sorted(matches)[-1]
            print(f"   ✅ Found: {annotations_file}")
            break
    
    if annotations_file is None:
        print("   ❌ No filtered annotations file found!")
        return False
    
    # Load and check annotations
    with open(annotations_file, 'r') as f:
        annotations_data = json.load(f)
    
    num_annotations = len(annotations_data['annotations'])
    print(f"   ✅ Contains {num_annotations} annotations")
    
    # Check images for first 3 questions
    print("\n3. Checking Images...")
    samples_checked = 0
    samples_found = 0
    
    for q in questions_data['questions'][:3]:
        samples_checked += 1
        image_id = q['image_id']
        
        possible_paths = [
            f'./datasets_/VQA/v2/images/train2014/COCO_train2014_{image_id:012d}.jpg',
            f'./datasets_/VQA/v2/images/val2014/COCO_val2014_{image_id:012d}.jpg',
            f'./train2014/COCO_train2014_{image_id:012d}.jpg',
            f'./val2014/COCO_val2014_{image_id:012d}.jpg'
        ]
        
        img_found = False
        for p in possible_paths:
            if os.path.exists(p):
                print(f"   ✅ Found image: {os.path.basename(p)}")
                img_found = True
                samples_found += 1
                break
        
        if not img_found:
            print(f"   ❌ Missing image for image_id: {image_id}")
    
    print(f"   Found {samples_found}/{samples_checked} sample images")
    
    # Summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print(f"✅ Questions file: {questions_file}")
    print(f"✅ Total questions: {num_questions}")
    print(f"✅ Annotations file: {annotations_file}")
    print(f"✅ Total annotations: {num_annotations}")
    print(f"✅ Sample images checked: {samples_found}/{samples_checked}")
    
    if samples_found == samples_checked:
        print("\n🎉 All checks passed! Ready to run experiments.")
        print("\nNext step:")
        print("   python run_all_verbalized_methods.py --num_samples 10 --methods all --formats both --output_dir ./verbalized_outputs_test")
        return True
    else:
        print("\n⚠️  Some images are missing. Check image paths.")
        return False


if __name__ == "__main__":
    check_files()
