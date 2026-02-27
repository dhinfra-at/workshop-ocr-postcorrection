import os
import json
import torch
import getpass
from datetime import datetime
from pathlib import Path
from utils.metrics import cer
from tqdm import tqdm

# ==========================================
# CONFIGURATION PATHS
# ==========================================
HIDDEN_DATASET_PATH = os.path.join(Path.home(), "_hidden_", "test_dataset.json")

TASK_ONE_OUTPUT = os.path.join(Path.home(), "task_1_best_score.json")
TASK_TWO_OUTPUT = os.path.join(Path.home(), "task_2_best_score.json")
TASK_THREE_OUTPUT = os.path.join(Path.home(), "task_3_best_score.json")

TASK_ONE_HISTORY = os.path.join(Path.home(), "task_1_history.jsonl")
TASK_TWO_HISTORY = os.path.join(Path.home(), "task_2_history.jsonl")
TASK_THREE_HISTORY = os.path.join(Path.home(), "task_3_history.jsonl")

TEAM_NAME_FILE = os.path.join(Path.home(), "team_name.txt")
# ==========================================


def set_team_name(name: str):
    """Set your team name for the leaderboard.
    
    Usage:
        from utils.submit import set_team_name
        set_team_name("The OCR Wizards 🧙")
    """
    name = name.strip()
    if not name:
        print("❌ Team name cannot be empty.")
        return
    if len(name) > 30:
        print("❌ Team name too long (max 30 characters).")
        return
    
    with open(TEAM_NAME_FILE, "w", encoding="utf-8") as f:
        f.write(name)
    
    print(f"✅ Team name set to: {name}")
    print("   This will appear on the leaderboard instead of your username.")
    
def get_team_name() -> str:
    """Get the current team name, or username if not set."""
    if os.path.exists(TEAM_NAME_FILE):
        try:
            with open(TEAM_NAME_FILE, "r", encoding="utf-8") as f:
                name = f.read().strip()
                if name:
                    return name
        except:
            pass
    return getpass.getuser()

def show_team_name():
    """Display current team name setting."""
    if os.path.exists(TEAM_NAME_FILE):
        with open(TEAM_NAME_FILE, "r", encoding="utf-8") as f:
            name = f.read().strip()
        if name:
            print(f"🏷️  Your team name: {name}")
            return
    print(f"🏷️  No team name set. Using username: {getpass.getuser()}")
    print("   Use set_team_name('Your Team') to set one.")
    

def _log_run(history_file: str, run_data: dict):
    """Append a run to the history file."""
    with open(history_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(run_data, ensure_ascii=False) + "\n")
        
def show_history(task_num: int, show_all_columns: bool = False):
    """Display experiment history for a task as a formatted table.
    
    Usage in notebook:
        from utils.submit import show_history
        show_history(1)  # Show Task 1 history
        show_history(2, show_all_columns=True)  # Show all hyperparameters
    
    Args:
        task_num: Which task (1, 2, or 3)
        show_all_columns: If True, show all hyperparameters. If False, show compact view.
    """
    history_files = {1: TASK_ONE_HISTORY, 2: TASK_TWO_HISTORY, 3: TASK_THREE_HISTORY}
    
    if task_num not in history_files:
        print("Invalid task number. Use 1, 2, or 3.")
        return
    
    history_file = history_files[task_num]
    
    if not os.path.exists(history_file):
        print(f"No history for Task {task_num} yet. Run some experiments first!")
        return
    
    try:
        import pandas as pd
        
        runs = []
        with open(history_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    runs.append(json.loads(line))
        
        if not runs:
            print("History file is empty.")
            return
        
        df = pd.DataFrame(runs)
        
        # Expand hyperparameters for Task 2/3
        if "hyperparameters" in df.columns:
            hp_df = pd.json_normalize(df["hyperparameters"].dropna())
            if not hp_df.empty:
                df = df.drop("hyperparameters", axis=1)
                hp_df.index = df.index[:len(hp_df)]
                df = pd.concat([df, hp_df], axis=1)
        
        # Truncate prompt for display
        if "system_prompt" in df.columns:
            df["prompt"] = df["system_prompt"].str[:40].str.replace('\n', ' ') + "..."
            df = df.drop("system_prompt", axis=1)
        
        # Drop user column (redundant in personal history)
        if "user" in df.columns:
            df = df.drop("user", axis=1)
        
        # Simplify target_modules to count
        if "target_modules" in df.columns:
            df["modules"] = df["target_modules"].apply(
                lambda x: f"{len(x)} layers" if isinstance(x, list) else str(x)
            )
            df = df.drop("target_modules", axis=1)
        
        # Sort by CER (best first) and add rank
        df = df.sort_values("cer").reset_index(drop=True)
        df.index = df.index + 1
        df.index.name = "#"
        
        # Shorten model name for display
        if "model" in df.columns:
            df["model"] = df["model"].apply(lambda x: x[:20] + "..." if len(str(x)) > 20 else x)
        
        # Compact view: select key columns only
        if not show_all_columns and task_num == 1:
            key_cols = ["cer", "name", "model", "time", "prompt"]
            key_cols = [c for c in key_cols if c in df.columns]
            df_display = df[key_cols].copy()
        elif not show_all_columns and task_num in [2, 3]:
            key_cols = ["cer", "name", "model", "r", "lora_alpha", "learning_rate", "max_steps", "modules", "prompt"]
            key_cols = [c for c in key_cols if c in df.columns]
            df_display = df[key_cols].copy()
        else:
            df_display = df
        
        # Remove empty name column if all names are empty
        if "name" in df_display.columns and df_display["name"].str.strip().eq("").all():
            df_display = df_display.drop("name", axis=1)
        
        # Format CER as percentage string
        df_display["cer"] = df_display["cer"].apply(lambda x: f"{x:.2f}%")
        
        # Shorten time to just HH:MM:SS
        if "time" in df_display.columns:
            df_display["time"] = df_display["time"].str.split(" ").str[-1]
        
        print(f"\n📊 Task {task_num} Experiment History ({len(df)} runs, sorted by CER)")
        print("=" * 70)
        
        # Display with pandas - wider output
        pd.set_option('display.max_colwidth', 50)
        pd.set_option('display.width', 200)
        
        from IPython.display import display
        display(df_display)
        
        if not show_all_columns and task_num in [2, 3]:
            print("\n💡 Tip: Use show_history(task, show_all_columns=True) for full details")
        
    except ImportError:
        # Fallback without pandas
        print(f"\n📊 Task {task_num} Experiment History")
        print("=" * 60)
        with open(history_file, "r", encoding="utf-8") as f:
            for i, line in enumerate(f, 1):
                run = json.loads(line)
                cer_val = run.get("cer", "?")
                time_val = run.get("time", "?")
                print(f"#{i}: CER={cer_val:.2f}% @ {time_val}")
        print("=" * 60)
        print("Install pandas for better display: pip install pandas")
        
def _get_model_name(model) -> str:
    """Extract model name from model config."""
    try:
        if hasattr(model, 'config') and hasattr(model.config, '_name_or_path'):
            name = model.config._name_or_path
            # Return just the model name, not full path
            return name.split('/')[-1]
        if hasattr(model, 'name_or_path'):
            return model.name_or_path.split('/')[-1]
    except:
        pass
    return "unknown"


def submit_task_1(system_prompt: str, model, tokenizer, terminators, run_name: str = ""):
    try:
        with open(HIDDEN_DATASET_PATH, "r", encoding="utf-8") as f:
            test_dataset = json.load(f)
    except FileNotFoundError:
        print(
            f"Error: Could not find '{HIDDEN_DATASET_PATH}'. Make sure you are running this in the correct directory."
        )
        return

    predictions = []
    ground_truths = []

    print("Running evaluation...")
    model.eval()

    for example in tqdm(test_dataset, desc="Scoring"):
        noisy = example.get("noisy", "")
        clean = example.get("clean", "")

        template = [
            {
                "role": "system",
                "content": system_prompt.strip()
            },
            {
                "role": "user",
                "content": noisy
            },
        ]

        prompt = tokenizer.apply_chat_template(template, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask,
                max_new_tokens=512,
                eos_token_id=terminators,
                pad_token_id=tokenizer.eos_token_id,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None
            )

        input_length = inputs.input_ids.shape[1]
        generated_tokens = outputs[0][input_length:]
        decoded_output = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()

        predictions.append(decoded_output)
        ground_truths.append(clean)

    final_cer = cer(ground_truths, predictions)
    username = getpass.getuser()
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Log this run to history
    model_name = _get_model_name(model)
    _log_run(TASK_ONE_HISTORY, {
        "cer": round(final_cer, 4),
        "time": current_time,
        "user": username,
        "model": model_name,
        "name": run_name or "",
        "system_prompt": system_prompt.strip(),
    })

    print("\n" + "=" * 50)
    print("EVALUATION COMPLETE")
    print("=" * 50)
    print(f"Current Run CER: {final_cer:.4f}")

    best_cer = float('inf')

    if os.path.exists(TASK_ONE_OUTPUT):
        try:
            with open(TASK_ONE_OUTPUT, "r", encoding="utf-8") as f:
                data = json.load(f)
                best_cer = data.get("cer", float('inf'))
        except (json.JSONDecodeError, ValueError):
            pass

    if final_cer < best_cer:
        print(f"🎉 NEW BEST SCORE! ({final_cer:.4f}% beat previous {best_cer if best_cer != float('inf') else 'None'})")

        output_data = {"cer": round(final_cer, 4), "time": current_time, "user": username}

        with open(TASK_ONE_OUTPUT, "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=4)
    else:
        print(f"Score {final_cer:.4f}% did not beat your current best of {best_cer:.4f}%.")

    print(f"📊 Run logged. Use show_history(1) to see all your experiments.")
    print("=" * 50)


def submit_task_2(system_prompt: str, model, tokenizer, hyperparameters: dict, terminators, run_name: str = ""):
    try:
        with open(HIDDEN_DATASET_PATH, "r", encoding="utf-8") as f:
            test_dataset = json.load(f)
    except FileNotFoundError:
        print(
            f"Error: Could not find '{HIDDEN_DATASET_PATH}'. Make sure you are running this in the correct directory."
        )
        return

    predictions = []
    ground_truths = []

    print("Running LoRA evaluation on hidden test set...")
    model.eval()

    for example in tqdm(test_dataset, desc="Scoring"):
        noisy = example.get("noisy", "")
        clean = example.get("clean", "")

        template = [
            {
                "role": "system",
                "content": system_prompt.strip()
            },
            {
                "role": "user",
                "content": noisy
            },
        ]

        prompt = tokenizer.apply_chat_template(template, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask,
                max_new_tokens=512,
                eos_token_id=terminators,
                pad_token_id=tokenizer.eos_token_id,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None
            )

        input_length = inputs.input_ids.shape[1]
        generated_tokens = outputs[0][input_length:]
        decoded_output = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()

        predictions.append(decoded_output)
        ground_truths.append(clean)

    final_cer = cer(ground_truths, predictions)
    username = getpass.getuser()
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Log this run to history
    model_name = _get_model_name(model)
    _log_run(TASK_TWO_HISTORY, {
        "cer": round(final_cer, 4),
        "time": current_time,
        "user": username,
        "model": model_name,
        "name": run_name or "",
        "system_prompt": system_prompt.strip(),
        "hyperparameters": hyperparameters,
    })

    print("\n" + "=" * 50)
    print("TASK 2 EVALUATION COMPLETE")
    print("=" * 50)
    print(f"Current Run CER: {final_cer:.4f}")

    best_cer = float('inf')

    if os.path.exists(TASK_TWO_OUTPUT):
        try:
            with open(TASK_TWO_OUTPUT, "r", encoding="utf-8") as f:
                data = json.load(f)
                best_cer = data.get("cer", float('inf'))
        except (json.JSONDecodeError, ValueError):
            pass

    if final_cer < best_cer:
        print(f"🎉 NEW BEST SCORE! ({final_cer:.4f}% beat previous {best_cer if best_cer != float('inf') else 'None'})")

        output_data = {
            "cer": round(final_cer, 4),
            "time": current_time,
            "user": username,
            "hyperparameters": hyperparameters
        }

        with open(TASK_TWO_OUTPUT, "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=4)
    else:
        print(f"Score {final_cer:.4f}% did not beat your current best of {best_cer:.4f}%.")

    print(f"📊 Run logged. Use show_history(2) to see all your experiments.")
    print("=" * 50)
    
def submit_task_3(system_prompt: str, model, tokenizer, hyperparameters: dict, terminators, run_name: str = ""):
    try:
        with open(HIDDEN_DATASET_PATH, "r", encoding="utf-8") as f:
            test_dataset = json.load(f)
    except FileNotFoundError:
        print(
            f"Error: Could not find '{HIDDEN_DATASET_PATH}'. Make sure you are running this in the correct directory."
        )
        return

    predictions = []
    ground_truths = []

    print("Running LoRA evaluation on hidden test set (Task 3)...")
    model.eval()

    for example in tqdm(test_dataset, desc="Scoring"):
        noisy = example.get("noisy", "")
        clean = example.get("clean", "")

        template = [
            {
                "role": "system",
                "content": system_prompt.strip()
            },
            {
                "role": "user",
                "content": noisy
            },
        ]

        prompt = tokenizer.apply_chat_template(template, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask,
                max_new_tokens=512,
                eos_token_id=terminators,
                pad_token_id=tokenizer.eos_token_id,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None
            )

        input_length = inputs.input_ids.shape[1]
        generated_tokens = outputs[0][input_length:]
        decoded_output = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()

        predictions.append(decoded_output)
        ground_truths.append(clean)

    final_cer = cer(ground_truths, predictions)
    username = getpass.getuser()
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Log this run to history
    model_name = _get_model_name(model)
    _log_run(TASK_THREE_HISTORY, {
        "cer": round(final_cer, 4),
        "time": current_time,
        "user": username,
        "model": model_name,
        "name": run_name or "",
        "system_prompt": system_prompt.strip(),
        "hyperparameters": hyperparameters,
    })

    print("\n" + "=" * 50)
    print("TASK 3 EVALUATION COMPLETE")
    print("=" * 50)
    print(f"Current Run CER: {final_cer:.4f}")

    best_cer = float('inf')

    if os.path.exists(TASK_THREE_OUTPUT):
        try:
            with open(TASK_THREE_OUTPUT, "r", encoding="utf-8") as f:
                data = json.load(f)
                best_cer = data.get("cer", float('inf'))
        except (json.JSONDecodeError, ValueError):
            pass

    if final_cer < best_cer:
        print(f"🎉 NEW BEST SCORE! ({final_cer:.4f}% beat previous {best_cer if best_cer != float('inf') else 'None'})")

        output_data = {
            "cer": round(final_cer, 4),
            "time": current_time,
            "user": username,
            "hyperparameters": hyperparameters
        }

        with open(TASK_THREE_OUTPUT, "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=4)
    else:
        print(f"Score {final_cer:.4f}% did not beat your current best of {best_cer:.4f}%.")

    print(f"📊 Run logged. Use show_history(3) to see all your experiments.")
    print("=" * 50)