# Endless Runner Imitation Bot

## Structure
- `ai.py` - entrypoint: gather / train / play
- `game.py` - screen capture, preprocessing, input listening, live inference, action execution
- `dataset_augmentation.py` - mirror augmentation with left/right label swap
- `image_check.py` - dataset review, delete, relabel
- `config.py` - change classes, keys, capture region, preprocessing crop, thresholds

## Commands
```bash
python ai.py gather
python dataset_augmentation.py
python ai.py train
python ai.py train augmented
python image_check.py
python ai.py play
```

## Change points
- classes and keys: `config.py` -> `ACTIONS`, `ACTION_TO_KEY`
- capture area: `config.py` -> `GAME_REGION`
- preprocessing crop: `config.py` -> `PREPROCESS_CROP`
- object checklist: `config.py` -> `IMPORTANT_OBJECTS`
- live action filters: `config.py` -> cooldown / confidence constants
