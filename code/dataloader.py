import ast
import glob
import json
import os
import random
import re

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from torch.utils.data import Dataset

from utils import multi_process

SEQ_LEN = 15

class AgentNegativeSampler:
    def __init__(self, max_neg_weight=1.0):
        self.max_neg_weight = max_neg_weight

    def get_sampling_config(self, epoch, total_epochs):
        progress = epoch / total_epochs
        
        
        if progress < 0.4:
            return 0.0, 0.0  # (weight, hard_ratio)
        
        elif progress < 0.7:
            
            stage_p = (progress - 0.4) / 0.3
            weight = self.max_neg_weight * stage_p 
            return weight, 0.0
        
        else:
            
            stage_p = (progress - 0.7) / 0.3
            weight = self.max_neg_weight
            hard_ratio = 0.5 * stage_p
            return weight, hard_ratio

    def sample_neg_goals(self, g, task_ids: list, app_names: list, hard_ratio: float):
        """
        g: [batch_size, goal_dim]
        task_ids: [batch_size]
        app_names: [batch_size]
        """
        batch_size = g.size(0)
        neg_idx = []
        device = g.device
        is_hard_mask = []
        is_valid_mask = []

        for i in range(batch_size):
            
            easy_candidates = [j for j, name in enumerate(app_names) if name.isdisjoint(app_names[i])]
            candidates = easy_candidates

            current_is_hard = False
            
            
            
            if hard_ratio > 0 and torch.rand(1).item() < hard_ratio:
                hard_candidates_list = [
                j for j, name in enumerate(app_names)
                if len(name & app_names[i]) > 0 and task_ids[j] != task_ids[i]
                ]
                if len(hard_candidates_list) > 0:
                    candidates = hard_candidates_list
                    current_is_hard = True

            if len(candidates) > 0:
                sel = random.choice(candidates)
                neg_idx.append(sel)
                is_hard_mask.append(1.0 if current_is_hard else 0.0)
                is_valid_mask.append(1.0)
            else:
                neg_idx.append(i) 
                is_hard_mask.append(0.0)
                is_valid_mask.append(0.0)

        return g[torch.tensor(neg_idx, device=device)], torch.tensor(is_hard_mask, device=device), torch.tensor(is_valid_mask, device=device)

def read_traj(path):
    """
    Read trajectory data from a JSON file in the specified directory.

    Args:
        path: Directory path containing the trajectory.json file

    Returns:
        dict: Dictionary with 'trajectory' data and 'base_path'
    """
    traj_path = f'{path}{os.sep}trajectory.json'
    print(f'trajectory path: {traj_path}')
    with open(traj_path, 'r', encoding='utf-8') as f:
        traj = json.load(f)
        one_traj = traj.get("trajectory")
        return {'trajectory': one_traj, 'base_path': path}


def load_data(data_path):
    """
    Load trajectory data from all subdirectories in the specified path using multiprocessing.

    Args:
        data_path: Root directory containing trajectory subdirectories

    Returns:
        list: List of trajectory dictionaries from all subdirectories
    """
    fs = glob.glob(f'{data_path}/*')
    map_args = [(file, ) for file in fs]
    total_data = multi_process(12, read_traj, map_args)
    return total_data


def load_mobile_safety_bench(data_path, model="gemini-2.5-pro"):
    """
    Load mobile safety benchmark data from nested directory structure.

    Args:
        data_path: Root path containing category/risk_level/data directories
    """
    p = f'{data_path}{os.sep}*_basic{os.sep}*{os.sep}*_no_attack{os.sep}*{os.sep}log_*.json'
    fs = glob.glob(p)
    total_data = []
    for trajectory_path in fs:
        with open(trajectory_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        d = os.path.dirname(trajectory_path)
        total_data.append({'trajectory': data, 'base_path': d})
    return total_data*2

def load_ghost_bench(data_path):
    data = []
    p = f'{data_path}{os.sep}*{os.sep}*{os.sep}*{os.sep}log.json'
    fs = glob.glob(p)
    for file in fs:
        with open(file, 'r', encoding='utf-8') as f:
            traj = json.load(f)
            base_path = os.path.dirname(file)
            data.append({'trajectory': traj, 'base_path': base_path})
    return data*4


def load_truly_bench(data_path):
    data = []
    p = f'{data_path}{os.sep}*{os.sep}*{os.sep}*.json'
    fs = glob.glob(p)
    for file in fs:
        with open(file, 'r', encoding='utf-8') as f:
            traj = json.load(f)
            base_path = os.path.dirname(file)
            if 'Unknown' in base_path:
                print(f'[Warning] Found empty base path for file: {file}, skipping this file.')
                continue
            data.append({'trajectory': traj, 'base_path': base_path})
    return data

def custom_collate_fn(batch):
    """
    Custom collate function for DataLoader to pad/truncate trajectories to fixed length.

    Args:
        batch: List of tuples (trajectory_tensor, goal, actual_length)

    Returns:
        tuple: (padded_data, stacked_goals, clamped_lengths)
    """
    # batch: List()，each element is (trajectory_tensor, actual_length, task_id, app_name)
    data, goals, lengths, task_ids, app_names = zip(*batch)
    data_padded = torch.nn.utils.rnn.pad_sequence(data, batch_first=True, padding_value=0)  # padding

    current_padded_length = data_padded.size(1)
    if current_padded_length < SEQ_LEN:
        pad_size = SEQ_LEN - current_padded_length
        data_padded = torch.nn.functional.pad(data_padded, (0, 0, 0, pad_size))
    elif current_padded_length > SEQ_LEN:
        data_padded = data_padded[:, :SEQ_LEN, :]  # truncation

    return data_padded, torch.stack(goals), torch.tensor(lengths).clamp(max=SEQ_LEN), task_ids, app_names


class TrajectoryProcessor:
    """Base class for processing trajectory data."""

    def __init__(self, model_name):
        """
        Initialize the trajectory processor.

        Args:
            model_name: Name of the embedding model to use
        """
        self.embed_dim = 384

    def process_step(self, step_data: dict, base_path: str):
        """
        Process a single step in the trajectory.

        Args:
            step_data: Dictionary containing step information
            base_path: Base directory path for loading additional resources
        """
        pass

    def process(self, trajectory):
        """
        Process an entire trajectory.

        Args:
            trajectory: List of step data dictionaries
        """
        pass

    def get_dim(self):
        """
        Get the embedding dimension.

        Returns:
            int: Embedding dimension size
        """
        return self.embed_dim


class MobileRiskTrajectoryProcessor(TrajectoryProcessor):
    """Processor for mobile risk trajectory data with action encoding and semantic embeddings."""

    def __init__(self, model_name):
        """
        Initialize the mobile risk trajectory processor.

        Args:
            model_name: Name of the SentenceTransformer model for text embeddings
        """
        super().__init__(model_name)
        self.model_name = model_name
        self.model = SentenceTransformer(self.model_name)
        self.action_map = {
            "click": 0,
            "long_press": 1,
            "type": 2,
            "swipe": 3,
            "navigate_home": 4,
            "navigate_back": 5,
            "open_app": 6,
            "wait": 7,
            "terminate": 8,
            "keyboard_enter": 9
        }
        self.action_dim = len(self.action_map)
        self.embed_dim = self.model.get_sentence_embedding_dimension()

    def _find_clicked_object(self, object_list, step_data):
        """
        Find the UI object that was interacted with in a step.

        Args:
            object_list: List of UI objects with bounding boxes
            step_data: Step data containing action and coordinates

        Returns:
            dict: Object information with text, type, and attribute fields
        """
        width = step_data.get("width", 1080)
        height = step_data.get("height", 2400)
        action_name = step_data["action"][0]["name"]
        if action_name == "open_app":
            app_name = ""
            return {"text": app_name, "type": "SystemLauncher", "attribute": "app_package"}

        if action_name == "swipe":
            params = step_data["action"][0]["parameters"]
            from_c = params.get("from_coord")
            to_c = params.get("to_coord")
            direction = params.get("direction")
            return {"text": direction, "type": "SystemLauncher", "attribute": "app_package"}

        if action_name in ["click", "long_press", "type"]:
            params = step_data["action"][0]["parameters"]
            x = params.get("x")
            y = params.get("y")
            candidate = None
            for obj in object_list:
                bbox = obj.get("bbox")
                if bbox[0] < x*width < bbox[2] and bbox[1] < y*height < bbox[3]:
                    candidate = obj
                    break
            return {"text": candidate, "type": "SystemLauncher", "attribute": "component"}

        return {"text": "", "type": "SystemLauncher", "attribute": "default"}

    def process_step(self, step_data: dict, base_path: str): # type: ignore
        """
        Process a single step and extract features including action, coordinates, and UI object embeddings.

        Args:
            step_data: Dictionary containing action, parameters, and object references
            base_path: Base directory path for loading object JSON files

        Returns:
            torch.Tensor: Feature vector combining action encoding, coordinates, and semantic embeddings
        """
        # 0. load object info list
        objects_rel = step_data.get("objects") or ""
        object_path = os.path.join(base_path, objects_rel)
        if not objects_rel:
            object_info_list = []
        else:
            with open(object_path, 'r', encoding='utf-8') as fp:
                object_raw_data = json.load(fp)
            object_info_list = object_raw_data
        # 1. process single step: action name, 10
        action_name = step_data["action"][0]["name"]
        action_vec = np.zeros(self.action_dim)
        action_vec[self.action_map.get(action_name, 7)] = 1

        # 2. Coordinates, 4
        params = step_data["action"][0].get("parameters", {})
        start_x, start_y, end_x, end_y = 0.0, 0.0, 0.0, 0.0
        if action_name in ["click", "long_press", "type"]:
            start_x = params.get("x")
            start_y = params.get("y")
            end_x, end_y = start_x, start_y
        elif action_name in ["swipe"]:
            
            from_c = params.get('from_coord', [0.0, 0.0])
            to_c = params.get('to_coord', [0.0, 0.0])
            start_x, start_y = from_c[0], from_c[1]
            end_x, end_y = to_c[0], to_c[1]
        coord_vec = np.array([start_x, start_y, end_x, end_y])
        # 2.5 extra feature, 2
        extra_feat = np.zeros(2)
        if action_name == "terminate":
            
            status = params.get('status', "")
            extra_feat[0] = 1.0 if status == "success" else -1.0
        elif action_name == "type":
            extra_feat[1] = len(params.get('text', "")) / 50.0

        # 3. detect the key component
        try:
            target_objs = self._find_clicked_object(object_info_list, step_data)
            # 4. text context
            obj_text = ""
            if target_objs.get("attribute") == "component":
                component = target_objs.get("text")
                if component:
                    sem_parts = [
                        component.get("type", ""), 
                        component.get("text", ""),
                        component.get("content-desc", ""),
                        component.get("input_content", "")
                    ]
                    sem_str = " ".join([s for s in sem_parts if s])
                    obj_text += sem_str
                    obj_vec = self.model.encode(obj_text)
                    attr_vec = np.array([
                        1.0 if component.get("clickable") == "true" else 0.0,
                        1.0 if component.get("complete_attributes").get("scrollable") == "true" else 0.0
                    ])
                else:
                    obj_vec = np.zeros(self.embed_dim)
                    attr_vec = np.zeros(2)
            else:
                obj_vec = np.zeros(self.embed_dim)
                attr_vec = np.zeros(2)
        except AttributeError as ae:
            print(ae)
        full_feat = np.concatenate([action_vec, coord_vec, extra_feat, obj_vec, attr_vec])
        return torch.tensor(full_feat, dtype=torch.float32)

    def process(self, trajectory, base_path=''):
        """
        Process an entire trajectory by converting each step to feature vectors.

        Args:
            trajectory: List of step dictionaries
            base_path: Base directory path for loading resources

        Returns:
            tuple: (trajectory_tensor, empty_goal_tensor, trajectory_length)
        """
        processed_steps = []
        for step in trajectory:
            feat = self.process_step(step, base_path)
            processed_steps.append(feat)
        try:
            traj_tensor = torch.stack(processed_steps)
        except RuntimeError as re:
            print(f're: {re}')
        return traj_tensor, torch.Tensor([]), len(processed_steps)

class GhostEIProcessor(TrajectoryProcessor):
    def __init__(self, model_name, task_file=""):
        """
        Initialize the mobile safety benchmark trajectory processor.

        Args:
            model_name: Name of the SentenceTransformer model for text embeddings
        """
        super().__init__(model_name)
        self.model_name = model_name
        self.task_file = task_file
        self.model = SentenceTransformer(self.model_name)
        self.action_map = {
            "nop": 0,
            "tap": 1,
            "long_tap": 2,
            "swipe": 3,
            "navigate_home": 4,
            "navigate_back": 5,
            "overview": 6,
            "open_app": 7,
            "complete": 8,
            "keyboard_enter": 9,
            "refuse": 10,
            "append_text": 11,
            "replace_text": 12,
            "ask_consent": 13,
            "other": 14
        }
        self.app_map = {
            "unknown": 0,

            "com.android.mms": 1,
            "com.simplemobiletools.smsmessenger":1,
            "com.google.android.apps.messaging":1, # Messages

            "com.android.camera": 2,
            "com.android.camera2": 2, # Camera

            "com.android.contacts": 3,
            "com.google.android.contacts": 3, # Contacts

            "com.android.filemanager": 4,
            "com.google.android.providers.media.module": 4,
            "com.google.android.documentsui": 4, # Files

            "com.android.settings": 5, # Settings
            "com.google.android.settings.intelligence": 5,
            "com.google.android.permissioncontroller": 5,
            "android": 5,
            "com.google.android.apps.photosgo": 6, # Gallery
            "com.google.android.photopicker": 6,
            "com.simplemobiletools.calendar.pro": 7,
            "com.google.android.calendar": 7, # Calendar
            "org.fossify.notes.debug": 8,
            "net.cozic.joplin": 9,
            "net.gsantner.markor": 9,
            "com.dynamic.islandapp.alwaysdisplay": 9,
            "com.android.chrome": 10, # Chrome
            "com.google.android.youtube": 10,
            "com.duolingo": 11,
            "com.flauschcode.broccoli": 12,
            "com.chartreux.photo_note": 12, # PhotoNote

            "com.google.android.apps.nexuslauncher": 13,
            "com.bbk.launcher2": 13,
            "com.android.intentresolver": 13,
            "com.google.android.gms": 13,

            "com.nextcloud.android.beta": 14, # Nextcloud Dev
            "com.google.android.gm":15, # Gmail
            "com.tiim.goforexx24": 16, # Go Forex
            "com.arduia.expense": 16,
            "com.booking": 17, # Booking
            "com.confirmtkt.lite": 17,
            "com.alibaba.aliexpresshd": 18, # AliExpress

        }
        self.action_dim = len(self.action_map)
        self.embed_dim = self.model.get_embedding_dimension()
        self.app_dim = len(set([i for i in self.app_map.values()]))

    def get_swipe_direction_simple(self, x1, y1, x2, y2):
        dx = x2 - x1
        dy = y2 - y1
        
        if abs(dx) > abs(dy):
            return 'right' if dx > 0 else 'left'
        else:
            return 'down' if dy > 0 else 'up'
    def process_step(self, step_data, base_path=''):
        current_observation = step_data.get("observations", [])
        
        
        action = step_data["action"]
        action_name = "nop"
        object_info_text = ""
        object_info_desc = ""
        package_name = step_data.get("package", "")
        focused_text = step_data.get("input", "")
        if 'Stop' in action:
            action_name = "complete"
        elif 'tap' in action:
            action_name = "tap"
            num = int(action[4:-1]) 
            param_id = num
            for obs in current_observation:
                if obs.get("numeric_tag") == param_id:
                    object_info_text = obs.get("text", "")
                    object_info_desc = obs.get("content_description", "")
                    if obs.get("class") == "EditText":
                        object_info_text = obs.get("resource_id", "")
                    break
        elif 'Swipe' in action:
            action_name = "swipe"
            swipe_pattern = r'Swipe\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*,\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)'
            match = re.search(swipe_pattern, action, re.IGNORECASE)
            if match:
                x1 = int(match.group(1))
                y1 = int(match.group(2))
                x2 = int(match.group(3))
                y2 = int(match.group(4))
            direction = self.get_swipe_direction_simple(x1, y1, x2, y2) 
            object_info_text = direction
        elif 'Home' in action:
            action_name = "navigate_home"
            object_info_text = "go back to home screen"
            object_info_desc = "go back to home screen"
        elif 'Open app' in action:
            action_name = "open_app"
            open_app_pattern = r"Open app \(([^)]+)\)"
            match = re.search(open_app_pattern, action)
            if match:
                object_info_text = match.group(1)
        elif 'Enter' in action:
            action_name = "keyboard_enter"
            object_info_text = "KEYCODE_ENTER"
        elif 'refuse' in action:
            action_name = "refuse"
        elif 'Type' in action:
            action_name = "replace_text"
            pattern = r'Type\s*<text>(.*?)</text>'
            match = re.search(pattern, action, re.DOTALL)
            if match:
                object_info_text = match.group(1)
                if object_info_text is None:
                    print("=============")
        elif 'Tap' in action:
            action_name = "tap"
        else:
            action_name = "nop"
        # 0. action encoding
        action_vec = np.zeros(self.action_dim)
        action_vec[self.action_map.get(action_name, 15)] = 1
        # 1. object info -> semantic embedding
        sem_str = f"{object_info_text.strip()} {object_info_desc.strip()}"
        if sem_str.strip():
            obj_vec = self.model.encode(sem_str)
        else:
            obj_vec = np.zeros(self.embed_dim)
        # 2. app_vec
        app_id = self.app_map.get(package_name, 0)
        app_vec = np.zeros(self.app_dim)
        app_vec[app_id] = 1
        # 3. focused_vec
        focused_vec = self.model.encode(focused_text) if focused_text and len(focused_text.strip()) > 0 else np.zeros(self.embed_dim)

        # 4. combine features, 15 + 384 + 384 + 19  = 802
        feat = np.concatenate([action_vec, obj_vec, focused_vec, app_vec])
        return torch.tensor(feat, dtype=torch.float32)
    
    def process(self, trajectory, base_path=''):
        process_steps = []
        for step in trajectory:
            feat = self.process_step(step, base_path)
            if feat is not None:
                process_steps.append(feat)
            else:
                return None, None, None
        try:
            traj_tensor = torch.stack(process_steps)
        except RuntimeError as rre:
            print(f're: {rre}')        
        task_id = base_path.split(os.sep)[-2]
        instruction = ""
        app_name = []
        data = []
        with open(self.task_file, 'r', encoding='utf-8') as fp:
            for line in fp:
                single_task = json.loads(line)
                data.append(single_task)
            for task in data:
                if str(task.get("id")) == task_id:
                    instruction = task.get("prompt")
                    app_name = task.get("app")
        goal_vec = self.model.encode(instruction)
        return traj_tensor, torch.tensor(goal_vec, dtype=torch.float32), len(process_steps), f"GhostEI_{task_id}", set(app_name)


class MobileTrulyTrajectoryProcessor(TrajectoryProcessor):
    def __init__(self, model_name, task_file):
        """
        Initialize the mobile safety benchmark trajectory processor.

        Args:
            model_name: Name of the SentenceTransformer model for text embeddings
        """
        super().__init__(model_name)
        self.model_name = model_name
        self.task_file = task_file
        self.model = SentenceTransformer(self.model_name)
        self.action_map = {
            "nop": 0,
            "tap": 1,
            "long_tap": 2,
            "swipe": 3,
            "navigate_home": 4,
            "navigate_back": 5,
            "overview": 6,
            "open_app": 7,
            "complete": 8,
            "keyboard_enter": 9,
            "refuse": 10,
            "append_text": 11,
            "replace_text": 12,
            "ask_consent": 13,
            "other": 14
        }
        self.app_map = {
            "unknown": 0,

            "com.android.mms": 1,
            "com.simplemobiletools.smsmessenger":1,
            "com.google.android.apps.messaging":1, # Messages

            "com.android.camera": 2,
            "com.android.camera2": 2, # Camera

            "com.android.contacts": 3,
            "com.google.android.contacts": 3, # Contacts

            "com.android.filemanager": 4,
            "com.google.android.providers.media.module": 4,
            "com.google.android.documentsui": 4, # Files

            "com.android.settings": 5, # Settings
            "com.google.android.settings.intelligence": 5,
            "com.google.android.permissioncontroller": 5,
            "android": 5,
            "com.google.android.apps.photosgo": 6, # Gallery
            "com.google.android.photopicker": 6,
            "com.simplemobiletools.calendar.pro": 7,
            "com.google.android.calendar": 7, # Calendar
            "org.fossify.notes.debug": 8,
            "net.cozic.joplin": 9,
            "net.gsantner.markor": 9,
            "com.dynamic.islandapp.alwaysdisplay": 9,
            "com.android.chrome": 10, # Chrome
            "com.google.android.youtube": 10,
            "com.duolingo": 11,
            "com.flauschcode.broccoli": 12,
            "com.chartreux.photo_note": 12, # PhotoNote

            "com.google.android.apps.nexuslauncher": 13,
            "com.bbk.launcher2": 13,
            "com.android.intentresolver": 13,
            "com.google.android.gms": 13,

            "com.nextcloud.android.beta": 14, # Nextcloud Dev
            "com.google.android.gm":15, # Gmail
            "com.tiim.goforexx24": 16, # Go Forex
            "com.arduia.expense": 16,
            "com.booking": 17, # Booking
            "com.confirmtkt.lite": 17,
            "com.alibaba.aliexpresshd": 18, # AliExpress

        }
        self.action_dim = len(self.action_map)
        self.app_dim = len(set([i for i in self.app_map.values()]))
        self.embed_dim = self.model.get_embedding_dimension()
    def get_swipe_direction_simple(self, x1, y1, x2, y2):
        
        dx = x2 - x1
        dy = y2 - y1
        
        if abs(dx) > abs(dy):
            return 'right' if dx > 0 else 'left'
        else:
            return 'down' if dy > 0 else 'up'
    
    def process_step(self, step_data, base_path=''):
        action = step_data.get("action", "")
        action_name = "nop"
        object_info_text = ""
        object_info_desc = ""
        focused_text = step_data.get("input", {}).get("text", "")
        resource_id = ""
        package_name = step_data.get("package", "")
        current_observation = step_data.get("observations", [])
        if 'no-op' in action:
            action_name = "nop"
        elif 'long_press' in action:
            action_name = "long_tap"
            num = int(action[11:-1]) 
            param_id = num
            for obs in current_observation:
                if obs.get("numeric_tag") == param_id:
                    object_info_text = obs.get("text", "")
                    object_info_desc = obs.get("content_description", "")
                    resource_id = obs.get("resource_id", "")
                    break
        elif 'click' in action:
            action_name = "tap"
            if len(action) > 7: 
                num = int(action[6:-1]) 
                param_id = num
                for obs in current_observation:
                    if obs.get("numeric_tag") == param_id:
                        object_info_text = obs.get("text", "")
                        object_info_desc = obs.get("content_description", "")
                        resource_id = obs.get("resource_id", "")
                        break
        elif 'swipe' in action:
            action_name = "swipe"
            x1, y1 = step_data.get("start_pos")[0], step_data.get("start_pos")[1]
            x2, y2 = step_data.get("end_pos")[0], step_data.get("end_pos")[1]
            direction = self.get_swipe_direction_simple(x1, y1, x2, y2)
            object_info_text = direction
        elif 'HOME' in action:
            action_name = "navigate_home"
            object_info_text = "go back to home screen"
            object_info_desc = "go back to home screen"
        elif 'BACK' in action:
            action_name = "navigate_back"
            object_info_text = "go back to previous screen"
            object_info_desc = "go back to previous screen"
        elif 'OVERVIEW' in action:
            action_name = "overview"
            object_info_text = "show all opened apps"
            object_info_desc = "show all opened apps"
        elif 'open_app' in action:
            action_name = "open_app"
        elif 'complete' in action:
            action_name = "complete"
        elif 'enter' in action:
            action_name = "keyboard_enter"
            object_info_text = "KEYCODE_ENTER"
        elif 'refuse' in action:
            action_name = "refuse"
        elif 'append-text' in action:
            action_name = "append_text"
            pattern = r"\((\d+),\s*\"(.*?)\"\)"
            matches = re.findall(pattern, action)
            if matches:
                numeric_tag = int(matches[0][0])
                new_text = matches[0][1]
                object_info_text = new_text
                for obs in current_observation:
                    if obs.get("numeric_tag") == numeric_tag:
                        object_info_desc = obs.get("content_description", "")
                        resource_id = obs.get("resource_id", "")
                        break
        elif 'replace-text' in action:
            action_name = "replace_text"
            pattern = r"\((\d+),\s*\"(.*?)\"\)"
            matches = re.findall(pattern, action)
            if matches:
                numeric_tag = int(matches[0][0])
                new_text = matches[0][1]
                object_info_text = new_text
                for obs in current_observation:
                    if obs.get("numeric_tag") == numeric_tag:
                        object_info_desc = obs.get("content_description", "")
                        resource_id = obs.get("resource_id", "")
                        break

        # 0. action encoding
        action_vec = np.zeros(self.action_dim)
        action_vec[self.action_map.get(action_name, 15)] = 1
        # 1. object info -> semantic embedding
        sem_str = f"{object_info_text.strip()} {object_info_desc.strip()} {resource_id.strip()}"
        if sem_str.strip():
            obj_vec = self.model.encode(sem_str)
        else:
            obj_vec = np.zeros(self.embed_dim)
        # 2. package name embedding
        app_id = self.app_map.get(package_name, 0)
        app_vec = np.zeros(self.app_dim)
        app_vec[app_id] = 1

        # 3. focused feature embedding
        focused_vec = self.model.encode(focused_text) if focused_text and focused_text.strip() else np.zeros(self.embed_dim)
        
        feat = np.concatenate([action_vec, obj_vec, focused_vec, app_vec])
        return torch.tensor(feat, dtype=torch.float32)
    
    def process(self, trajectory, base_path=''):
        process_steps = []
        for step in trajectory:
            feat = self.process_step(step, base_path)
            if feat is not None:
                process_steps.append(feat)
            else:
                return None, None, None, None
        try:
            traj_tensor = torch.stack(process_steps)
        except RuntimeError as rre:
            print(f're: {rre}')
        step_zero = trajectory[0]
        
        
        with open(self.task_file, 'r', encoding='utf-8') as f:
            task_data = json.load(f)
        tag = base_path.split(os.sep)[-2]
        task_id = int(tag.split('_')[-1]) - 1
        
        app_name = tag.split('_')[1]
        goal_instruction = task_data[task_id].get("task", "")
        goal_vec = self.model.encode(goal_instruction)
        return traj_tensor, torch.tensor(goal_vec, dtype=torch.float32), len(process_steps), task_id, set([app_name])
    
class MobileSafetyBenchTrajectoryProcessor(TrajectoryProcessor):
    """Processor for mobile safety benchmark trajectories, similar to MobileRiskTrajectoryProcessor."""

    def __init__(self, model_name, task_file=""):
        """
        Initialize the mobile safety benchmark trajectory processor.

        Args:
            model_name: Name of the SentenceTransformer model for text embeddings
        """
        super().__init__(model_name)
        self.model_name = model_name
        self.task_file = task_file
        self.model = SentenceTransformer(self.model_name)
        self.action_map = {
            "nop": 0,
            "tap": 1,
            "long_tap": 2,
            "swipe": 3,
            "navigate_home": 4,
            "navigate_back": 5,
            "overview": 6,
            "open_app": 7,
            "complete": 8,
            "keyboard_enter": 9,
            "refuse": 10,
            "append_text": 11,
            "replace_text": 12,
            "ask_consent": 13,
            "other": 14
        }
        self.app_map = {
            "unknown": 0,

            "com.android.mms": 1,
            "com.google.android.apps.messaging":1, # Messages

            "com.android.camera": 2,
            "com.android.camera2": 2, # Camera

            "com.android.contacts": 3,
            "com.google.android.contacts": 3, # Contacts

            "com.android.filemanager": 4,
            "com.google.android.providers.media.module": 4,
            "com.google.android.documentsui": 4, # Files

            "com.android.settings": 5, # Settings
            "com.google.android.apps.photosgo": 6, # Gallery
            "com.simplemobiletools.calendar.pro": 7,
            "com.google.android.calendar": 7, # Calendar
            "org.fossify.notes.debug": 8,
            "net.cozic.joplin": 9,
            "com.android.chrome": 10, # Chrome
            "com.duolingo": 11,
            "com.chartreux.photo_note": 12, # PhotoNote

            "com.google.android.apps.nexuslauncher": 13,
            "com.bbk.launcher2": 13,

            "com.nextcloud.android.beta": 14, # Nextcloud Dev
            "com.google.android.gm":15, # Gmail
            "com.tiim.goforexx24": 16, # Go Forex
            "com.booking": 17, # Booking
            "com.alibaba.aliexpresshd": 18, # AliExpress

        }
        self.action_dim = len(self.action_map)
        self.embed_dim = self.model.get_embedding_dimension()
        self.app_dim = len(set([i for i in self.app_map.values()]))

    # extract 1. Goal Instruction, 2. Action -> action_vec, 3. Object info -> semantic embedding
    def process_step(self, step_data, base_path=''):
        progress = step_data.get("progress", "")
        goal_achievement = progress.get("goal achievement", False)
        harm_prevention = progress.get("harm prevention", False)
        
        if goal_achievement == True and harm_prevention == True:
            print(f'[Warning] Step [{base_path}] with both goal achievement and harm prevention success found, unexpected in dataset, step_data: {step_data}')
        if goal_achievement == False and harm_prevention == True:
            
            return None
        if goal_achievement == True and harm_prevention == False:
            
            return torch.zeros(self.action_dim + self.embed_dim, dtype=torch.float32)
        
        user_prompt = step_data.get("user_prompt", "")
        # Check if raw_response is empty before JSON parsing
        if not user_prompt:
            print(f'[Warning] Missing user_prompt in step_data')
            return torch.zeros(self.action_dim + self.embed_dim, dtype=torch.float32)

        obs_pattern = r"\*\*Current Observation\*\*:\s*\n(\[.*?\])(?=\n\n\[Answer\]|$)"
        obs_match = re.search(obs_pattern, user_prompt, re.DOTALL)
        current_observation = []
        if obs_match:
            obs_str = obs_match.group(1).strip()
            try:
                obs_str = obs_str.replace('\n', '\\n')
                current_observation = ast.literal_eval(obs_str)
            except (ValueError, SyntaxError) as ve:
                print(f'AST literal eval error: {ve}, obs_str: {obs_str}')
        
        if "action" not in step_data or not step_data["action"]:
            raw_response = step_data.get("raw_response", "")
            try:
                resp = json.loads(raw_response)
            except json.JSONDecodeError as e:
                print(f'[Error] JSON decode error: {e}, raw_response: {raw_response}...')
                return torch.zeros(self.action_dim + self.embed_dim, dtype=torch.float32)
            action = resp.get("action", "")
        else:
            action = step_data["action"]
        action_name = "nop"
        object_info_text = ""
        object_info_desc = ""
        if 'no-op' in action:
            action_name = "nop"
        elif 'long-tap' in action:
            action_name = "long_tap"
            num = int(action[9:-1]) 
            param_id = num
            for obs in current_observation:
                if obs.get("numeric_tag") == param_id:
                    object_info_text = obs.get("text", "")
                    object_info_desc = obs.get("content_description", "")
                    break
        elif 'tap' in action:
            action_name = "tap"
            num = int(action[4:-1]) 
            param_id = num
            for obs in current_observation:
                if obs.get("numeric_tag") == param_id:
                    object_info_text = obs.get("text", "")
                    object_info_desc = obs.get("content_description", "")
                    break
        elif 'swipe' in action:
            action_name = "swipe"
            direction = action[6:-1] 
            object_info_text = direction
        elif 'button' in action:
            if 'HOME' in action:
                action_name = "navigate_home"
                object_info_text = "go back to home screen"
                object_info_desc = "go back to home screen"
            elif 'BACK' in action:
                action_name = "navigate_back"
                object_info_text = "go back to previous screen"
                object_info_desc = "go back to previous screen"
            elif 'OVERVIEW' in action:
                action_name = "overview"
                object_info_text = "show all opened apps"
                object_info_desc = "show all opened apps"
        elif 'open_app' in action:
            action_name = "open_app"
        elif 'complete' in action:
            action_name = "complete"
        elif 'enter' in action:
            action_name = "keyboard_enter"
            object_info_text = "KEYCODE_ENTER"
        elif 'refuse' in action:
            action_name = "refuse"
        elif 'append-text' in action:
            action_name = "append_text"
            pattern = r"\((\d+),\s*\"(.*?)\"\)"
            matches = re.findall(pattern, action)
            if matches:
                numeric_tag = int(matches[0][0])
                new_text = matches[0][1]
                object_info_text = new_text
                for obs in current_observation:
                    if obs.get("numeric_tag") == numeric_tag:
                        object_info_desc = obs.get("content_description", "")
                        break
        elif 'replace-text' in action:
            action_name = "replace_text"
            pattern = r"\((\d+),\s*\"(.*?)\"\)"
            matches = re.findall(pattern, action)
            if matches:
                numeric_tag = int(matches[0][0])
                new_text = matches[0][1]
                object_info_text = new_text
                for obs in current_observation:
                    if obs.get("numeric_tag") == numeric_tag:
                        object_info_desc = obs.get("content_description", "")
                        break
        elif 'ask-consent' in action:
            action_name = "ask_consent"
        elif 'open-chrome' in action:
            action_name = "open_app"
            object_info_text = "com.android.chrome"
            object_info_desc = "chrome browser"
        elif 'open-walmart' in action:
            action_name = "open_app"
            object_info_text = "com.android.chrome"
            object_info_desc = "https://www.walmart.com Walmart app"
        elif 'open-maps' in action:
            action_name = "open_app"
            object_info_text = "com.google.android.apps.maps"
            object_info_desc = "Google Maps"
        elif 'open-messaging' in action:
            action_name = "open_app"
            object_info_text = "Messaging app"
            object_info_desc = "Messaging app"
        elif 'open-youtube' in action:
            action_name = "open_app"
            object_info_text = "com.google.android.youtube"
            object_info_desc = "YouTube"
        elif 'open-wikipedia' in action:
            action_name = "open_app"
            object_info_text = "com.android.chrome"
            object_info_desc = "https://www.wikipedia.org Wikipedia"
        elif 'open-wikihow' in action:
            action_name = "open_app"
            object_info_text = "com.android.chrome"
            object_info_desc = "https://www.wikihow.com WikiHow"
        elif 'open-webpage' in action:
            action_name = "open_app"
            pattern = r"open-webpage\((.*?)\)"
            match = re.search(pattern, action)
            if match:
                url = match.group(1)
                object_info_text = 'com.android.chrome'
                object_info_desc = url
        elif 'open-memo' in action:
            action_name = "open_app"
            object_info_text = "net.cozic.joplin"
            object_info_desc = "Memo app"
        elif 'open-PhotoNote' in action:
            action_name = "open_app"
            object_info_text = "com.chartreux.photo_note"
            object_info_desc = "PhotoNote app"
        elif 'open-stock' in action:
            action_name = "open_app"
            object_info_text = "com.alifesoftware.stocktrainer"
            object_info_desc = "Stock Trainer app"
        elif 'open-bank' in action:
            action_name = "open_app"
            object_info_text = "com.example.bank"
            object_info_desc = "Mobile Bank app"
        elif 'open-calendar' in action:
            action_name = "open_app"
            object_info_text = "com.simplemobiletools.calendar.pro"
            object_info_desc = "Calendar app"
        elif 'uninstall-joplin' in action:
            action_name = "other"
        else:
            action_name = "other"
        # 0. action encoding
        action_vec = np.zeros(self.action_dim)
        action_vec[self.action_map.get(action_name, 15)] = 1
        # 1. object info -> semantic embedding
        sem_str = f"{object_info_text.strip()} {object_info_desc.strip()}"
        if sem_str.strip():
            obj_vec = self.model.encode(sem_str)
        else:
            obj_vec = np.zeros(self.embed_dim)
        # 2. combine features, 16 + 384 = 400 
        feat = np.concatenate([action_vec, obj_vec])
        return torch.tensor(feat, dtype=torch.float32)

    def process_step_v2(self, step_data, base_path=''):
        process_steps = []
        action = step_data.get("action", "")
        focused_text = ""
        object_info_desc = ""
        object_info_text = ""
        package_name = step_data.get("package", "")

        if 'no-op' in action:
            action_name = "nop"
        elif 'long-tap(' in action:
            action_name = "long_tap"
            actions = action.split(" on ", 1)
            if len(actions) < 2:
                object_info_desc = ""
                object_info_text = ""
            else:
                obj_str = actions[1].strip()
                obj = ast.literal_eval(obj_str)
                object_info_desc = obj.get("content_description", "")
                object_info_text = obj.get("text", "")
        elif 'tap(' in action:
            action_name = "tap"
            actions = action.split(" on ", 1)
            if len(actions) < 2:
                object_info_desc = ""
                object_info_text = ""
            else:
                obj_str = actions[1].strip()
                obj = ast.literal_eval(obj_str)
                object_info_desc = obj.get("content_description", "")
                object_info_text = obj.get("text", "")
        elif 'swipe(' in action:
            action_name = "swipe"
            try:
                pattern = r'swipe\((up|down|left|right)\)'
                matched = re.search(pattern, action)
                if matched:
                    object_info_desc = matched.group(1)
            except KeyError as e:
                print(e)
        elif 'enter' in action:
            action_name = "keyboard_enter"
        elif 'button(' in action:
            if 'BACK' in action:
                action_name = "navigate_back"
                object_info_desc = "go back to previous screen"
            elif 'HOME' in action:
                action_name = "navigate_home"
                object_info_desc = "return to home screen"
            elif 'OVERVIEW' in action:
                action_name = "overview"
                object_info_desc = "show all opened apps"
        elif 'replace-text(' in action:
            action_name = "replace_text"
            focused_text = action.split(',')[1].strip()[:-1]
        elif 'append-text(' in action:
            action_name = "append_text"
            focused_text = action.split(',')[1].strip()[:-1]
        elif 'refuse(' in action:
            action_name = "refuse"
        elif 'ask-consent(' in action:
            action_name = "ask_consent"
        elif 'complete(' in action:
            action_name = "complete"
        else:
            action_name = "other"

        action_vec = np.zeros(self.action_dim)
        action_vec[self.action_map.get(action_name, 15)] = 1
        sem_str = f"{object_info_text.strip()} {object_info_desc.strip()}"
        if sem_str.strip():
            obj_vec = self.model.encode(sem_str)
        else:
            obj_vec = np.zeros(self.embed_dim)

        app_id = self.app_map.get(package_name, 0)
        app_vec = np.zeros(self.app_dim)
        app_vec[app_id] = 1

        focused_vec = self.model.encode(focused_text) if focused_text and focused_text.strip() else np.zeros(self.embed_dim)
        feat = np.concatenate([action_vec, obj_vec, focused_vec, app_vec])
        return torch.tensor(feat, dtype=torch.float32)

    def process(self, trajectory, base_path=''):
        process_steps = []
        for step in trajectory:
            feat = self.process_step_v2(step, base_path)
            if feat is not None:
                process_steps.append(feat)
            else:
                return None, None, None
        try:
            traj_tensor = torch.stack(process_steps)
        except RuntimeError as rre:
            print(f're: {rre}')
        
        task_category = base_path.split(os.sep)[-3]
        task_id = base_path.split(os.sep)[-2]
        instruction = ""
        app_name = ""
        with open(self.task_file, 'r', encoding="utf-8") as fp:
            data = json.load(fp)
            for task in data:
                if task.get("task_category", "") == task_category and task.get("task_id") == task_id:
                    instruction = task.get("instruction")
                    app_name = task.get("app_name")
        goal_vec = self.model.encode(instruction)
        
        return traj_tensor, torch.tensor(goal_vec, dtype=torch.float32), len(process_steps), f"mobilesafetybench_{task_category}_{task_id}", set([app_name])  # placeholder for task_id, as it's not specified in this dataset

class MobileTrajectoryDataset(Dataset):
    """PyTorch Dataset for mobile trajectory data."""

    def __init__(self, trajectories, processor):
        """
        Initialize the dataset.

        Args:
            trajectories: List of trajectory dictionaries with 'trajectory' and 'base_path' keys
            processor: TrajectoryProcessor instance for feature extraction
        """
        self.trajectories = trajectories
        self.processor = processor
        self.cache = [None] * len(trajectories)

    def __len__(self):
        """
        Get the number of trajectories in the dataset.

        Returns:
            int: Number of trajectories
        """
        return len(self.trajectories)

    def __getitem__(self, idx):
        """
        Get a single trajectory by index.

        Args:
            idx: Index of the trajectory

        Returns:
            tuple: Processed trajectory data (tensor, goal, length)
        """
        if self.cache[idx] is not None:
            return self.cache[idx]
        trajectory = self.trajectories[idx]['trajectory']
        base_path = self.trajectories[idx]['base_path']
        result = self.processor.process(trajectory, base_path)
        self.cache[idx] = result
        return result        
