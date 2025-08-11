"""
Dataset Enhancement Script for Code Review Automation
====================================================

This script provides various techniques to enhance and augment the existing datasets
for better model performance and robustness.
"""

import pandas as pd
import numpy as np
import re
import random
from typing import List, Tuple, Dict
import ast
import nltk
from collections import defaultdict
import pickle

class CodeReviewDatasetEnhancer:
    def __init__(self, data_path: str):
        """Initialize the dataset enhancer with the raw data path."""
        self.data_path = data_path
        self.load_datasets()
        
    def load_datasets(self):
        """Load the raw datasets."""
        self.train_df = pd.read_csv(f"{self.data_path}/raw_data_splitted/train.csv")
        self.val_df = pd.read_csv(f"{self.data_path}/raw_data_splitted/val.csv")
        self.test_df = pd.read_csv(f"{self.data_path}/raw_data_splitted/test.csv")
        
        print(f"Loaded datasets:")
        print(f"  Training: {len(self.train_df)} samples")
        print(f"  Validation: {len(self.val_df)} samples")
        print(f"  Test: {len(self.test_df)} samples")

    def analyze_dataset_quality(self):
        """Analyze the quality and characteristics of the dataset."""
        analysis = {}
        
        for name, df in [("train", self.train_df), ("val", self.val_df), ("test", self.test_df)]:
            # Basic statistics
            analysis[name] = {
                'total_samples': len(df),
                'avg_comment_length': df['comment'].str.len().mean(),
                'avg_before_length': df['before'].str.len().mean(),
                'avg_after_length': df['after'].str.len().mean(),
                'empty_comments': df['comment'].isna().sum(),
                'empty_before': df['before'].isna().sum(),
                'empty_after': df['after'].isna().sum(),
            }
            
            # Comment type analysis
            comment_types = self.categorize_comments(df['comment'])
            analysis[name]['comment_categories'] = comment_types
            
        return analysis

    def categorize_comments(self, comments: pd.Series) -> Dict[str, int]:
        """Categorize comments into different types."""
        categories = defaultdict(int)
        
        for comment in comments.dropna():
            comment_lower = comment.lower()
            
            if any(word in comment_lower for word in ['bug', 'error', 'fix', 'issue']):
                categories['bug_fix'] += 1
            elif any(word in comment_lower for word in ['refactor', 'clean', 'improve', 'optimize']):
                categories['refactoring'] += 1
            elif any(word in comment_lower for word in ['style', 'format', 'convention']):
                categories['style'] += 1
            elif any(word in comment_lower for word in ['test', 'coverage', 'assert']):
                categories['testing'] += 1
            elif any(word in comment_lower for word in ['security', 'vulnerability', 'safe']):
                categories['security'] += 1
            elif any(word in comment_lower for word in ['performance', 'efficient', 'speed']):
                categories['performance'] += 1
            else:
                categories['other'] += 1
                
        return dict(categories)

    def data_augmentation_strategies(self):
        """Implement various data augmentation strategies."""
        
        # 1. Synonym replacement for comments
        def augment_comment_synonyms(comment: str) -> str:
            """Replace words with synonyms in comments."""
            synonyms = {
                'use': ['utilize', 'employ', 'apply'],
                'fix': ['repair', 'correct', 'resolve'],
                'improve': ['enhance', 'better', 'optimize'],
                'remove': ['delete', 'eliminate', 'drop'],
                'add': ['include', 'insert', 'append'],
                'change': ['modify', 'update', 'alter'],
                'check': ['verify', 'validate', 'test'],
                'should': ['must', 'ought to', 'needs to'],
            }
            
            words = comment.split()
            for i, word in enumerate(words):
                word_lower = word.lower().strip('.,!?')
                if word_lower in synonyms and random.random() < 0.3:
                    words[i] = random.choice(synonyms[word_lower])
            
            return ' '.join(words)
        
        # 2. Code variable name variation
        def augment_code_variables(code: str) -> str:
            """Create variations by changing variable names."""
            # Extract variable patterns
            var_pattern = r'\bVAR_(\d+)\b'
            method_pattern = r'\bMETHOD_(\d+)\b'
            type_pattern = r'\bTYPE_(\d+)\b'
            
            # Create mapping for variations
            variables = re.findall(var_pattern, code)
            methods = re.findall(method_pattern, code)
            types = re.findall(type_pattern, code)
            
            # Randomly shuffle some identifiers
            if random.random() < 0.3:
                var_mapping = {f"VAR_{v}": f"VAR_{random.randint(1, 100)}" for v in variables}
                for old, new in var_mapping.items():
                    code = code.replace(old, new)
            
            return code
        
        # 3. Paraphrasing comments
        def paraphrase_comment(comment: str) -> str:
            """Create paraphrased versions of comments."""
            paraphrase_rules = [
                (r"please use", "consider using"),
                (r"you should", "it's recommended to"),
                (r"don't use", "avoid using"),
                (r"this is better", "this approach is preferred"),
                (r"try to", "attempt to"),
                (r"make sure", "ensure that"),
            ]
            
            result = comment
            for pattern, replacement in paraphrase_rules:
                if random.random() < 0.4:
                    result = re.sub(pattern, replacement, result, flags=re.IGNORECASE)
            
            return result
        
        return {
            'synonym_replacement': augment_comment_synonyms,
            'variable_variation': augment_code_variables,
            'comment_paraphrasing': paraphrase_comment
        }

    def create_augmented_dataset(self, augmentation_factor: float = 0.2):
        """Create an augmented version of the training dataset."""
        augmentation_funcs = self.data_augmentation_strategies()
        
        augmented_samples = []
        num_to_augment = int(len(self.train_df) * augmentation_factor)
        
        # Randomly sample rows to augment
        sample_indices = random.sample(range(len(self.train_df)), num_to_augment)
        
        for idx in sample_indices:
            row = self.train_df.iloc[idx].copy()
            
            # Apply random augmentations
            if random.random() < 0.7:  # 70% chance to augment comment
                row['comment'] = augmentation_funcs['synonym_replacement'](row['comment'])
                if random.random() < 0.5:
                    row['comment'] = augmentation_funcs['comment_paraphrasing'](row['comment'])
            
            if random.random() < 0.3:  # 30% chance to augment code
                row['before'] = augmentation_funcs['variable_variation'](row['before'])
                row['after'] = augmentation_funcs['variable_variation'](row['after'])
            
            augmented_samples.append(row)
        
        # Combine original and augmented data
        augmented_df = pd.DataFrame(augmented_samples)
        enhanced_train_df = pd.concat([self.train_df, augmented_df], ignore_index=True)
        
        print(f"Enhanced training dataset: {len(enhanced_train_df)} samples (added {len(augmented_df)})")
        return enhanced_train_df

    def create_hard_negative_samples(self):
        """Create hard negative samples for better model training."""
        hard_negatives = []
        
        # Strategy 1: Swap comments between similar code changes
        for i in range(min(1000, len(self.train_df))):
            row1 = self.train_df.iloc[i]
            # Find another row with similar before code
            similar_rows = self.train_df[
                self.train_df['before'].str.len().between(
                    len(row1['before']) - 50, len(row1['before']) + 50
                )
            ].sample(1)
            
            if len(similar_rows) > 0:
                row2 = similar_rows.iloc[0]
                # Create hard negative by swapping comments
                hard_negative = row1.copy()
                hard_negative['comment'] = row2['comment']
                hard_negative['after'] = row1['before']  # No change
                hard_negatives.append(hard_negative)
        
        return pd.DataFrame(hard_negatives)

    def filter_and_clean_data(self):
        """Apply data filtering and cleaning strategies."""
        
        def clean_dataset(df):
            cleaned_df = df.copy()
            
            # Remove samples with extremely short comments
            cleaned_df = cleaned_df[cleaned_df['comment'].str.len() > 10]
            
            # Remove samples where before and after are identical
            cleaned_df = cleaned_df[cleaned_df['before'] != cleaned_df['after']]
            
            # Remove samples with very long sequences (potential outliers)
            max_length = 2000
            cleaned_df = cleaned_df[
                (cleaned_df['comment'].str.len() < max_length) &
                (cleaned_df['before'].str.len() < max_length) &
                (cleaned_df['after'].str.len() < max_length)
            ]
            
            # Remove potential duplicates
            cleaned_df = cleaned_df.drop_duplicates(subset=['comment', 'before', 'after'])
            
            return cleaned_df
        
        # Apply cleaning to all datasets
        self.train_df_cleaned = clean_dataset(self.train_df)
        self.val_df_cleaned = clean_dataset(self.val_df)
        self.test_df_cleaned = clean_dataset(self.test_df)
        
        print("Data cleaning results:")
        print(f"  Training: {len(self.train_df)} -> {len(self.train_df_cleaned)}")
        print(f"  Validation: {len(self.val_df)} -> {len(self.val_df_cleaned)}")
        print(f"  Test: {len(self.test_df)} -> {len(self.test_df_cleaned)}")

    def create_balanced_dataset(self):
        """Create balanced datasets based on comment categories."""
        
        # Analyze comment categories
        categories = self.categorize_comments(self.train_df['comment'])
        print("Comment category distribution:", categories)
        
        # Find the minimum category size for balancing
        min_size = min(categories.values())
        balanced_samples = []
        
        for category in categories.keys():
            category_samples = []
            for idx, comment in enumerate(self.train_df['comment']):
                if self.comment_belongs_to_category(comment, category):
                    category_samples.append(self.train_df.iloc[idx])
                    if len(category_samples) >= min_size:
                        break
            
            balanced_samples.extend(category_samples)
        
        balanced_df = pd.DataFrame(balanced_samples)
        print(f"Created balanced dataset with {len(balanced_df)} samples")
        
        return balanced_df

    def comment_belongs_to_category(self, comment: str, category: str) -> bool:
        """Check if a comment belongs to a specific category."""
        if pd.isna(comment):
            return False
            
        comment_lower = comment.lower()
        
        category_keywords = {
            'bug_fix': ['bug', 'error', 'fix', 'issue'],
            'refactoring': ['refactor', 'clean', 'improve', 'optimize'],
            'style': ['style', 'format', 'convention'],
            'testing': ['test', 'coverage', 'assert'],
            'security': ['security', 'vulnerability', 'safe'],
            'performance': ['performance', 'efficient', 'speed'],
        }
        
        if category in category_keywords:
            return any(word in comment_lower for word in category_keywords[category])
        
        return True  # 'other' category

    def export_enhanced_datasets(self, output_dir: str):
        """Export enhanced datasets in various formats."""
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        # Create augmented training set
        enhanced_train = self.create_augmented_dataset()
        
        # Apply cleaning
        self.filter_and_clean_data()
        
        # Export cleaned datasets
        self.train_df_cleaned.to_csv(f"{output_dir}/train_cleaned.csv", index=False)
        self.val_df_cleaned.to_csv(f"{output_dir}/val_cleaned.csv", index=False)
        self.test_df_cleaned.to_csv(f"{output_dir}/test_cleaned.csv", index=False)
        
        # Export augmented training set
        enhanced_train.to_csv(f"{output_dir}/train_augmented.csv", index=False)
        
        # Export balanced dataset
        balanced_df = self.create_balanced_dataset()
        balanced_df.to_csv(f"{output_dir}/train_balanced.csv", index=False)
        
        # Create hard negatives
        hard_negatives = self.create_hard_negative_samples()
        hard_negatives.to_csv(f"{output_dir}/hard_negatives.csv", index=False)
        
        print(f"Enhanced datasets exported to {output_dir}")


def main():
    """Main function to run dataset enhancement."""
    
    # Initialize enhancer
    enhancer = CodeReviewDatasetEnhancer("./datasets")
    
    # Analyze current dataset
    print("=== Dataset Analysis ===")
    analysis = enhancer.analyze_dataset_quality()
    for dataset_name, stats in analysis.items():
        print(f"\n{dataset_name.upper()} Dataset:")
        for key, value in stats.items():
            print(f"  {key}: {value}")
    
    # Create enhanced datasets
    print("\n=== Creating Enhanced Datasets ===")
    enhancer.export_enhanced_datasets("./datasets/enhanced")
    
    print("\n=== Enhancement Complete ===")
    print("Check the './datasets/enhanced' directory for improved datasets")


if __name__ == "__main__":
    main()
