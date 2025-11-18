"""
Football Match Result Prediction Model
Uses adaptive n_previous_matches to discover optimal feature combinations
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import log_loss, accuracy_score, classification_report
import pickle
import warnings
warnings.filterwarnings('ignore')


class MatchPredictor:
    """
    Football match result predictor with adaptive historical window.

    Features:
    - Discovers optimal n_previous_matches automatically
    - Learns feature importance weights
    - GPU-accelerated training
    - Handles both training and prediction modes
    """

    def __init__(self, config):
        """
        Initialize the predictor.

        Args:
            config (dict): Configuration dictionary with keys:
                - mode: 'training' or 'prediction'
                - n_previous_matches: [min, max] range to test (e.g., [2, 8])
                - model_type: 'lightgbm' (default)
                - eval_metric: 'log_loss' or 'accuracy'
                - use_gpu: True/False
                - save_path: Path to save/load model
        """
        self.config = config
        self.mode = config.get('mode', 'training')
        self.n_range = config.get('n_previous_matches', [2, 8])
        self.model_type = config.get('model_type', 'lightgbm')
        self.eval_metric = config.get('eval_metric', 'log_loss')
        self.use_gpu = config.get('use_gpu', True)
        self.save_path = config.get('save_path', 'best_model.pkl')

        # Will be set during training
        self.best_n = None
        self.best_model = None
        self.best_features = None
        self.feature_importance = None
        self.results_summary = []

        # Label encoding for results
        self.label_map = {'H': 0, 'D': 1, 'A': 2}
        self.inverse_label_map = {0: 'H', 1: 'D', 2: 'A'}


    def _load_and_prepare_data(self, matches_df, elo_df=None, year_min=2015):
        """
        Load and filter match data.

        Args:
            matches_df: DataFrame with match data
            elo_df: Optional Elo ratings DataFrame (not needed if Elo already in matches)
            year_min: Minimum year to include (default 2015 for better data quality)

        Returns:
            Filtered DataFrame sorted by date
        """
        df = matches_df.copy()

        # Convert date to datetime
        df['MatchDate'] = pd.to_datetime(df['MatchDate'])

        # Filter by year
        df = df[df['MatchDate'].dt.year >= year_min].copy()

        # Sort by date (critical for temporal features)
        df = df.sort_values('MatchDate').reset_index(drop=True)

        # Remove rows with missing target
        df = df[df['FTResult'].isin(['H', 'D', 'A'])].copy()

        print(f"Loaded {len(df):,} matches from {df['MatchDate'].min()} to {df['MatchDate'].max()}")
        print(f"Leagues: {df['Division'].nunique()}")
        print(f"Unique teams: {df['HomeTeam'].nunique() + df['AwayTeam'].nunique()}")

        return df


    def _get_team_last_n_matches(self, df, team, current_date, n):
        """
        Get a team's last n matches (both home and away) before a given date.

        Args:
            df: Full matches DataFrame
            team: Team name
            current_date: Current match date
            n: Number of previous matches to retrieve

        Returns:
            DataFrame with last n matches
        """
        # Get all matches where team played (home or away)
        team_matches = df[
            ((df['HomeTeam'] == team) | (df['AwayTeam'] == team)) &
            (df['MatchDate'] < current_date)
        ].copy()

        # Sort by date descending and take last n
        team_matches = team_matches.sort_values('MatchDate', ascending=False).head(n)

        return team_matches


    def _calculate_team_features(self, team_matches, team_name, n):
        """
        Calculate aggregated features from a team's last n matches.

        Args:
            team_matches: DataFrame with team's recent matches
            team_name: Name of the team
            n: Number of matches used (for naming features)

        Returns:
            Dictionary of features
        """
        features = {}

        if len(team_matches) == 0:
            # Return zeros if no historical data
            return {f'n{n}_matches_available': 0}

        features[f'n{n}_matches_available'] = len(team_matches)

        # Initialize accumulators
        goals_scored = []
        goals_conceded = []
        wins = 0
        draws = 0
        losses = 0
        points = 0
        shots = []
        shots_target = []
        corners = []
        fouls = []
        yellows = []
        reds = []

        for _, match in team_matches.iterrows():
            is_home = match['HomeTeam'] == team_name

            if is_home:
                goals_scored.append(match['FTHome'])
                goals_conceded.append(match['FTAway'])
                result = match['FTResult']

                # Match statistics (may be NaN)
                if pd.notna(match.get('HomeShots')):
                    shots.append(match['HomeShots'])
                if pd.notna(match.get('HomeTarget')):
                    shots_target.append(match['HomeTarget'])
                if pd.notna(match.get('HomeCorners')):
                    corners.append(match['HomeCorners'])
                if pd.notna(match.get('HomeFouls')):
                    fouls.append(match['HomeFouls'])
                if pd.notna(match.get('HomeYellow')):
                    yellows.append(match['HomeYellow'])
                if pd.notna(match.get('HomeRed')):
                    reds.append(match['HomeRed'])

                if result == 'H':
                    wins += 1
                    points += 3
                elif result == 'D':
                    draws += 1
                    points += 1
                else:
                    losses += 1
            else:
                goals_scored.append(match['FTAway'])
                goals_conceded.append(match['FTHome'])
                result = match['FTResult']

                # Match statistics (may be NaN)
                if pd.notna(match.get('AwayShots')):
                    shots.append(match['AwayShots'])
                if pd.notna(match.get('AwayTarget')):
                    shots_target.append(match['AwayTarget'])
                if pd.notna(match.get('AwayCorners')):
                    corners.append(match['AwayCorners'])
                if pd.notna(match.get('AwayFouls')):
                    fouls.append(match['AwayFouls'])
                if pd.notna(match.get('AwayYellow')):
                    yellows.append(match['AwayYellow'])
                if pd.notna(match.get('AwayRed')):
                    reds.append(match['AwayRed'])

                if result == 'A':
                    wins += 1
                    points += 3
                elif result == 'D':
                    draws += 1
                    points += 1
                else:
                    losses += 1

        # Basic features
        features[f'n{n}_avg_goals_scored'] = np.mean(goals_scored) if goals_scored else 0
        features[f'n{n}_avg_goals_conceded'] = np.mean(goals_conceded) if goals_conceded else 0
        features[f'n{n}_goal_difference'] = features[f'n{n}_avg_goals_scored'] - features[f'n{n}_avg_goals_conceded']

        features[f'n{n}_win_rate'] = wins / len(team_matches)
        features[f'n{n}_draw_rate'] = draws / len(team_matches)
        features[f'n{n}_loss_rate'] = losses / len(team_matches)
        features[f'n{n}_points'] = points
        features[f'n{n}_points_per_game'] = points / len(team_matches)

        # Advanced statistics (when available)
        features[f'n{n}_avg_shots'] = np.mean(shots) if shots else np.nan
        features[f'n{n}_avg_shots_target'] = np.mean(shots_target) if shots_target else np.nan
        features[f'n{n}_shot_accuracy'] = (np.mean(shots_target) / np.mean(shots)) if (shots and shots_target and np.mean(shots) > 0) else np.nan
        features[f'n{n}_avg_corners'] = np.mean(corners) if corners else np.nan
        features[f'n{n}_avg_fouls'] = np.mean(fouls) if fouls else np.nan
        features[f'n{n}_avg_yellows'] = np.mean(yellows) if yellows else np.nan
        features[f'n{n}_avg_reds'] = np.mean(reds) if reds else np.nan

        # Scoring efficiency (goals per shot on target)
        if shots_target and np.mean(shots_target) > 0:
            features[f'n{n}_scoring_efficiency'] = features[f'n{n}_avg_goals_scored'] / np.mean(shots_target)
        else:
            features[f'n{n}_scoring_efficiency'] = np.nan

        return features


    def _create_match_features(self, df, n):
        """
        Create features for all matches using last n games.

        Args:
            df: Matches DataFrame
            n: Number of previous matches to use

        Returns:
            DataFrame with engineered features
        """
        print(f"  Creating features for n={n}...")

        features_list = []

        for idx, row in df.iterrows():
            if idx % 5000 == 0:
                print(f"    Processing match {idx}/{len(df)}...")

            match_features = {
                'match_idx': idx,
                'MatchDate': row['MatchDate'],
                'HomeTeam': row['HomeTeam'],
                'AwayTeam': row['AwayTeam'],
                'FTResult': row['FTResult'],
            }

            # Get last n matches for both teams
            home_last_n = self._get_team_last_n_matches(df, row['HomeTeam'], row['MatchDate'], n)
            away_last_n = self._get_team_last_n_matches(df, row['AwayTeam'], row['MatchDate'], n)

            # Skip if not enough historical data
            if len(home_last_n) < min(2, n) or len(away_last_n) < min(2, n):
                continue

            # Calculate features for both teams
            home_features = self._calculate_team_features(home_last_n, row['HomeTeam'], n)
            away_features = self._calculate_team_features(away_last_n, row['AwayTeam'], n)

            # Add prefixes
            for k, v in home_features.items():
                match_features[f'home_{k}'] = v
            for k, v in away_features.items():
                match_features[f'away_{k}'] = v

            # Add current match Elo ratings (if available)
            if pd.notna(row.get('HomeElo')):
                match_features['home_elo'] = row['HomeElo']
            if pd.notna(row.get('AwayElo')):
                match_features['away_elo'] = row['AwayElo']
            if pd.notna(row.get('HomeElo')) and pd.notna(row.get('AwayElo')):
                match_features['elo_diff'] = row['HomeElo'] - row['AwayElo']

            # Add current form (if available)
            if pd.notna(row.get('Form3Home')):
                match_features['form3_home'] = row['Form3Home']
            if pd.notna(row.get('Form3Away')):
                match_features['form3_away'] = row['Form3Away']
            if pd.notna(row.get('Form5Home')):
                match_features['form5_home'] = row['Form5Home']
            if pd.notna(row.get('Form5Away')):
                match_features['form5_away'] = row['Form5Away']

            # Add betting odds (if available)
            if pd.notna(row.get('OddHome')):
                match_features['odd_home'] = row['OddHome']
            if pd.notna(row.get('OddDraw')):
                match_features['odd_draw'] = row['OddDraw']
            if pd.notna(row.get('OddAway')):
                match_features['odd_away'] = row['OddAway']

            # Derived features (relative differences)
            if f'home_n{n}_avg_goals_scored' in match_features and f'away_n{n}_avg_goals_scored' in match_features:
                match_features[f'n{n}_attack_diff'] = match_features[f'home_n{n}_avg_goals_scored'] - match_features[f'away_n{n}_avg_goals_scored']
                match_features[f'n{n}_defense_diff'] = match_features[f'away_n{n}_avg_goals_conceded'] - match_features[f'home_n{n}_avg_goals_conceded']
                match_features[f'n{n}_points_diff'] = match_features[f'home_n{n}_points'] - match_features[f'away_n{n}_points']

            features_list.append(match_features)

        features_df = pd.DataFrame(features_list)
        print(f"  Created {len(features_df):,} match features for n={n}")

        return features_df


    def _train_model(self, X_train, y_train, X_val, y_val):
        """
        Train a LightGBM classifier.

        Args:
            X_train, y_train: Training data
            X_val, y_val: Validation data

        Returns:
            Trained model
        """
        # LightGBM parameters
        params = {
            'objective': 'multiclass',
            'num_class': 3,
            'metric': 'multi_logloss',
            'boosting_type': 'gbdt',
            'num_leaves': 31,
            'learning_rate': 0.05,
            'feature_fraction': 0.8,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'verbose': -1,
            'device': 'gpu' if self.use_gpu else 'cpu',
            'gpu_platform_id': 0,
            'gpu_device_id': 0,
        }

        # Create datasets
        train_data = lgb.Dataset(X_train, label=y_train)
        val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

        # Train
        model = lgb.train(
            params,
            train_data,
            num_boost_round=500,
            valid_sets=[train_data, val_data],
            valid_names=['train', 'val'],
            callbacks=[
                lgb.early_stopping(stopping_rounds=50),
                lgb.log_evaluation(period=0)  # Suppress output
            ]
        )

        return model


    def discover_best_configuration(self, matches_df, elo_df=None):
        """
        Discover the best n_previous_matches and feature combination.

        Args:
            matches_df: DataFrame with match data
            elo_df: Optional Elo ratings DataFrame

        Returns:
            Dictionary with results summary
        """
        print("=" * 80)
        print("STARTING DISCOVERY PHASE")
        print("=" * 80)

        # Load and prepare data
        df = self._load_and_prepare_data(matches_df, elo_df)

        n_min, n_max = self.n_range
        best_score = float('inf') if self.eval_metric == 'log_loss' else 0

        for n in range(n_min, n_max + 1):
            print(f"\n{'=' * 80}")
            print(f"TESTING n_previous_matches = {n}")
            print(f"{'=' * 80}")

            # Create features
            features_df = self._create_match_features(df, n)

            if len(features_df) < 1000:
                print(f"  WARNING: Only {len(features_df)} matches available. Skipping n={n}")
                continue

            # Prepare training data
            # Drop non-feature columns
            feature_cols = [col for col in features_df.columns
                          if col not in ['match_idx', 'MatchDate', 'HomeTeam', 'AwayTeam', 'FTResult']]

            X = features_df[feature_cols].copy()
            y = features_df['FTResult'].map(self.label_map)

            # Handle missing values (fill with median)
            X = X.fillna(X.median())

            # Train/validation split (temporal split - last 20% for validation)
            split_idx = int(len(X) * 0.8)
            X_train, X_val = X[:split_idx], X[split_idx:]
            y_train, y_val = y[:split_idx], y[split_idx:]

            print(f"\n  Training samples: {len(X_train):,}")
            print(f"  Validation samples: {len(X_val):,}")
            print(f"  Features: {len(feature_cols)}")

            # Train model
            print(f"\n  Training LightGBM model...")
            model = self._train_model(X_train, y_train, X_val, y_val)

            # Evaluate
            y_pred_proba = model.predict(X_val, num_iteration=model.best_iteration)
            y_pred = np.argmax(y_pred_proba, axis=1)

            logloss = log_loss(y_val, y_pred_proba)
            acc = accuracy_score(y_val, y_pred)

            print(f"\n  RESULTS:")
            print(f"    Log Loss: {logloss:.4f}")
            print(f"    Accuracy: {acc:.4f}")

            # Get feature importance
            importance_df = pd.DataFrame({
                'feature': feature_cols,
                'importance': model.feature_importance(importance_type='gain')
            }).sort_values('importance', ascending=False)

            print(f"\n  TOP 10 MOST IMPORTANT FEATURES:")
            for i, row in importance_df.head(10).iterrows():
                print(f"    {row['feature']}: {row['importance']:.0f}")

            # Store results
            result = {
                'n': n,
                'log_loss': logloss,
                'accuracy': acc,
                'num_features': len(feature_cols),
                'num_samples': len(features_df),
                'feature_importance': importance_df,
                'model': model,
                'feature_cols': feature_cols
            }
            self.results_summary.append(result)

            # Update best model
            if self.eval_metric == 'log_loss':
                is_better = logloss < best_score
                if is_better:
                    best_score = logloss
            else:  # accuracy
                is_better = acc > best_score
                if is_better:
                    best_score = acc

            if is_better:
                print(f"\n  ⭐ NEW BEST MODEL! (n={n})")
                self.best_n = n
                self.best_model = model
                self.best_features = feature_cols
                self.feature_importance = importance_df

        # Final summary
        print("\n" + "=" * 80)
        print("DISCOVERY COMPLETE - FINAL SUMMARY")
        print("=" * 80)

        summary_df = pd.DataFrame([
            {
                'n': r['n'],
                'log_loss': r['log_loss'],
                'accuracy': r['accuracy'],
                'num_features': r['num_features'],
                'num_samples': r['num_samples']
            }
            for r in self.results_summary
        ])

        print("\n" + summary_df.to_string(index=False))

        print(f"\n🏆 BEST CONFIGURATION:")
        print(f"   n_previous_matches: {self.best_n}")
        print(f"   Log Loss: {summary_df.loc[summary_df['n'] == self.best_n, 'log_loss'].values[0]:.4f}")
        print(f"   Accuracy: {summary_df.loc[summary_df['n'] == self.best_n, 'accuracy'].values[0]:.4f}")
        print(f"   Features: {len(self.best_features)}")

        print(f"\n📊 TOP 15 MOST IMPORTANT FEATURES:")
        for i, row in self.feature_importance.head(15).iterrows():
            print(f"   {i+1}. {row['feature']}: {row['importance']:.0f}")

        # Save model
        self.save_model()

        return {
            'best_n': self.best_n,
            'summary': summary_df,
            'feature_importance': self.feature_importance
        }


    def save_model(self, path=None):
        """Save the trained model and configuration."""
        if path is None:
            path = self.save_path

        model_data = {
            'best_n': self.best_n,
            'best_model': self.best_model,
            'best_features': self.best_features,
            'feature_importance': self.feature_importance,
            'label_map': self.label_map,
            'inverse_label_map': self.inverse_label_map,
            'results_summary': self.results_summary
        }

        with open(path, 'wb') as f:
            pickle.dump(model_data, f)

        print(f"\n✅ Model saved to: {path}")


    def load_model(self, path=None):
        """Load a trained model and configuration."""
        if path is None:
            path = self.save_path

        with open(path, 'rb') as f:
            model_data = pickle.load(f)

        self.best_n = model_data['best_n']
        self.best_model = model_data['best_model']
        self.best_features = model_data['best_features']
        self.feature_importance = model_data['feature_importance']
        self.label_map = model_data['label_map']
        self.inverse_label_map = model_data['inverse_label_map']
        self.results_summary = model_data['results_summary']

        print(f"✅ Model loaded from: {path}")
        print(f"   n_previous_matches: {self.best_n}")
        print(f"   Features: {len(self.best_features)}")


    def predict(self, home_team, away_team, matches_df, match_date=None):
        """
        Predict match result probabilities.

        Args:
            home_team: Name of home team
            away_team: Name of away team
            matches_df: DataFrame with historical match data
            match_date: Date of the match (default: today)

        Returns:
            Dictionary with probabilities for each outcome
        """
        if self.best_model is None:
            raise ValueError("No model loaded. Please train or load a model first.")

        if match_date is None:
            match_date = pd.Timestamp.now()
        else:
            match_date = pd.to_datetime(match_date)

        print(f"\n{'=' * 60}")
        print(f"PREDICTING: {home_team} vs {away_team}")
        print(f"Date: {match_date.strftime('%Y-%m-%d')}")
        print(f"{'=' * 60}")

        # Prepare data
        df = self._load_and_prepare_data(matches_df, year_min=2015)

        # Get last n matches for both teams
        home_last_n = self._get_team_last_n_matches(df, home_team, match_date, self.best_n)
        away_last_n = self._get_team_last_n_matches(df, away_team, match_date, self.best_n)

        print(f"\nHistorical data:")
        print(f"  {home_team}: {len(home_last_n)} matches found")
        print(f"  {away_team}: {len(away_last_n)} matches found")

        if len(home_last_n) == 0 or len(away_last_n) == 0:
            print("\n⚠️ WARNING: Insufficient historical data for prediction")
            return {'Home': 0.33, 'Draw': 0.33, 'Away': 0.33}

        # Calculate features
        home_features = self._calculate_team_features(home_last_n, home_team, self.best_n)
        away_features = self._calculate_team_features(away_last_n, away_team, self.best_n)

        # Combine features
        match_features = {}
        for k, v in home_features.items():
            match_features[f'home_{k}'] = v
        for k, v in away_features.items():
            match_features[f'away_{k}'] = v

        # Add Elo (get most recent)
        home_latest = df[(df['HomeTeam'] == home_team) | (df['AwayTeam'] == home_team)].iloc[-1]
        away_latest = df[(df['HomeTeam'] == away_team) | (df['AwayTeam'] == away_team)].iloc[-1]

        if home_latest['HomeTeam'] == home_team and pd.notna(home_latest.get('HomeElo')):
            match_features['home_elo'] = home_latest['HomeElo']
        elif home_latest['AwayTeam'] == home_team and pd.notna(home_latest.get('AwayElo')):
            match_features['home_elo'] = home_latest['AwayElo']

        if away_latest['HomeTeam'] == away_team and pd.notna(away_latest.get('HomeElo')):
            match_features['away_elo'] = away_latest['HomeElo']
        elif away_latest['AwayTeam'] == away_team and pd.notna(away_latest.get('AwayElo')):
            match_features['away_elo'] = away_latest['AwayElo']

        if 'home_elo' in match_features and 'away_elo' in match_features:
            match_features['elo_diff'] = match_features['home_elo'] - match_features['away_elo']

        # Add derived features
        n = self.best_n
        if f'home_n{n}_avg_goals_scored' in match_features and f'away_n{n}_avg_goals_scored' in match_features:
            match_features[f'n{n}_attack_diff'] = match_features[f'home_n{n}_avg_goals_scored'] - match_features[f'away_n{n}_avg_goals_scored']
            match_features[f'n{n}_defense_diff'] = match_features[f'away_n{n}_avg_goals_conceded'] - match_features[f'home_n{n}_avg_goals_conceded']
            match_features[f'n{n}_points_diff'] = match_features[f'home_n{n}_points'] - match_features[f'away_n{n}_points']

        # Create feature vector
        X = pd.DataFrame([match_features])

        # Ensure all features are present (fill missing with 0)
        for col in self.best_features:
            if col not in X.columns:
                X[col] = 0

        X = X[self.best_features]
        X = X.fillna(X.median() if len(X) > 1 else 0)

        # Predict
        probs = self.best_model.predict(X, num_iteration=self.best_model.best_iteration)[0]

        result = {
            'Home': float(probs[0]),
            'Draw': float(probs[1]),
            'Away': float(probs[2])
        }

        print(f"\n📊 PREDICTION:")
        print(f"   Home Win: {result['Home']*100:.1f}%")
        print(f"   Draw:     {result['Draw']*100:.1f}%")
        print(f"   Away Win: {result['Away']*100:.1f}%")

        # Show key features for this prediction
        print(f"\n🔑 KEY STATS (last {self.best_n} matches):")
        print(f"   {home_team}:")
        print(f"     Goals/game: {match_features.get(f'home_n{n}_avg_goals_scored', 0):.2f}")
        print(f"     Win rate: {match_features.get(f'home_n{n}_win_rate', 0)*100:.1f}%")
        print(f"     Points/game: {match_features.get(f'home_n{n}_points_per_game', 0):.2f}")
        print(f"   {away_team}:")
        print(f"     Goals/game: {match_features.get(f'away_n{n}_avg_goals_scored', 0):.2f}")
        print(f"     Win rate: {match_features.get(f'away_n{n}_win_rate', 0)*100:.1f}%")
        print(f"     Points/game: {match_features.get(f'away_n{n}_points_per_game', 0):.2f}")

        return result


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    """
    Example usage in Jupyter Notebook
    """

    # Load data
    print("Loading data...")
    matches_df = pd.read_csv('data/Matches.csv')
    elo_df = pd.read_csv('data/EloRatings.csv')  # Optional, Elo already in matches

    # -------------------------------------------------------------------------
    # PHASE 1: TRAINING (Discovery Mode)
    # -------------------------------------------------------------------------

    config_training = {
        'mode': 'training',
        'n_previous_matches': [2, 8],  # Test n=2,3,4,5,6,7,8
        'model_type': 'lightgbm',
        'eval_metric': 'log_loss',  # or 'accuracy'
        'use_gpu': True,  # Set to False if no GPU
        'save_path': 'best_model.pkl'
    }

    predictor = MatchPredictor(config_training)
    results = predictor.discover_best_configuration(matches_df, elo_df)

    # -------------------------------------------------------------------------
    # PHASE 2: PREDICTION (Inference Mode)
    # -------------------------------------------------------------------------

    config_prediction = {
        'mode': 'prediction',
        'save_path': 'best_model.pkl'
    }

    predictor_pred = MatchPredictor(config_prediction)
    predictor_pred.load_model()

    # Predict a match
    probs = predictor_pred.predict('Bayern Munich', 'Real Madrid', matches_df)

    # Predict another match
    probs = predictor_pred.predict('Arsenal', 'Liverpool', matches_df)
