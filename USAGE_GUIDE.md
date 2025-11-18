# Football Match Prediction Model - Usage Guide

## 📋 Overview

This model discovers the optimal number of previous matches (n) to use for predicting football match results, along with the most important features.

## 🚀 Quick Start

### Phase 1: Training (Discovery)

```python
import pandas as pd
from model import MatchPredictor

# Load data
matches_df = pd.read_csv('data/Matches.csv')

# Configure training
config = {
    'mode': 'training',
    'n_previous_matches': [2, 8],  # Will test n=2,3,4,5,6,7,8
    'use_gpu': True,  # Set False if no GPU
    'save_path': 'best_model.pkl'
}

# Train and discover best configuration
predictor = MatchPredictor(config)
results = predictor.discover_best_configuration(matches_df)
```

**Output:**
- Tests each value of n from 2 to 8
- Reports Log Loss and Accuracy for each
- Selects best n automatically
- Shows top features by importance
- Saves model to `best_model.pkl`

### Phase 2: Prediction

```python
# Load trained model
config = {
    'mode': 'prediction',
    'save_path': 'best_model.pkl'
}

predictor = MatchPredictor(config)
predictor.load_model()

# Predict match
probs = predictor.predict('Bayern Munich', 'Real Madrid', matches_df)

# Output:
# {
#   'Home': 0.45,  # 45% chance Bayern wins
#   'Draw': 0.28,  # 28% chance draw
#   'Away': 0.27   # 27% chance Real Madrid wins
# }
```

## 🎯 Features Engineered

For each team's last n matches, the model calculates:

### Basic Stats
- Average goals scored/conceded
- Goal difference
- Win/draw/loss rates
- Points and points per game

### Advanced Stats (when available)
- Average shots, shots on target
- Shot accuracy
- Scoring efficiency
- Average corners, fouls, cards

### Relative Features
- Attack difference (home vs away)
- Defense difference
- Points difference
- Elo difference

### Current State
- Elo ratings
- Form (last 3 and 5 matches)
- Betting odds (when available)

## 📊 Model Details

- **Algorithm**: LightGBM (Gradient Boosting)
- **GPU Support**: Yes (CUDA)
- **Evaluation**: Log Loss (primary), Accuracy (secondary)
- **Data**: 2015-2025 matches (~160k matches)
- **Temporal Split**: 80% train, 20% validation
- **Missing Data**: Filled with median values

## 💡 Tips

1. **First run takes time**: Feature engineering for 7 different n values on 160k+ matches
2. **GPU strongly recommended**: ~10x faster than CPU
3. **Team names must match**: Use exact names from dataset (e.g., "Bayern Munich" not "Bayern")
4. **Check data availability**: Model warns if insufficient historical data for prediction

## 🔧 Configuration Options

```python
config = {
    'mode': 'training' or 'prediction',
    'n_previous_matches': [min, max],  # Range to test
    'model_type': 'lightgbm',          # Only option currently
    'eval_metric': 'log_loss',         # or 'accuracy'
    'use_gpu': True,                    # GPU acceleration
    'save_path': 'model.pkl'           # Where to save/load
}
```

## 📈 Expected Performance

Based on similar football prediction tasks:
- **Accuracy**: ~55-65% (compared to ~33% random baseline)
- **Log Loss**: ~0.95-1.05 (lower is better)
- **Note**: Football is inherently unpredictable!

## 🐛 Troubleshooting

**GPU Error**: Set `use_gpu: False` in config

**Team not found**: Check exact spelling in `matches_df['HomeTeam'].unique()`

**Insufficient data**: Team needs at least 2 matches in database

**Memory error**: Reduce `n_previous_matches` range (e.g., [3, 6])
