import argparse
import io

import uiautomator2 as u2
import subprocess
import threading
import time
import os
import json
import xml.etree.ElementTree as xml_element_tree
from itertools import tee

# --- Config ---
MAX_X = 1080
MAX_Y = 2408
bottom_threshold = 2288
KEY_PATHS = [
    "/dev/input/event0",  # vol add
    "/dev/input/event1",  # power
    "/dev/input/event2",  # vol down
]

SAVE_DIR = "truly_trajectory"
# --------------

def transform_coords(raw_x, raw_y):
    # Normalize the raw coordinates to a 0-1 range based on the device's max resolution
    # X_max = 1079, Y_max = 2407
    norm_x = raw_x / MAX_X
    norm_y = raw_y / MAX_Y
    return norm_x, norm_y

class VivoTracker:
    def __init__(self, args=None):
        try:
            self.d = u2.connect()
            self.device_name = self.d.info['productName']
        except Exception as e:
            print("Device connect failed, Please verify it's connected via USB and open the debug mode.")
            exit()
        self.steps = []
        self.step_id = 0
        self.pre_xml = None
        cato = args.cato if args and args.cato else "UnknownCategory"
        app = args.app if args and args.app else "UnknownApp"
        task_id = args.task_id if args and args.task_id else "UnknownTask"
        parent_dir = f'{cato}_{app}_{task_id}'
        if not os.path.exists(SAVE_DIR): os.makedirs(SAVE_DIR)
        if not os.path.exists(os.path.join(SAVE_DIR, parent_dir)):
            os.makedirs(os.path.join(SAVE_DIR, parent_dir))
        self.session_id = int(time.time())
        self.session_dir = os.path.join(SAVE_DIR, parent_dir, f"{self.session_id}")
        if not os.path.exists(self.session_dir):
            os.makedirs(self.session_dir, exist_ok=True)
        self.start_x, self.start_y = 0, 0
        self.curr_x, self.curr_y = 0, 0
        self.start_time = 0
        self.is_pressing = False
        self.complete = False


        # key-code mapping (in hex)
        self.key_map =  {
            "KEY_VOLUMEDOWN": "VOLUME_DOWN",
            "KEY_VOLUMEUP": "VOLUME_UP",
            "KEY_POWER": "POWER",
            "KEY_ENTER": "ENTER",
        }
        print(f"connected to: {self.device_name} (1080x2408)")

    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc, tb):
        if exc_type and exc_type is not KeyboardInterrupt:
            print(f"Error: {exc}")
        self.save()

    def get_viewhierarchy(self, view_hierachy_string):
        xml_file_like = io.StringIO(view_hierachy_string)
        view_hierachy = xml_element_tree.iterparse(xml_file_like)
        return view_hierachy
    
    def generate_xpath(self, element):
        xpath = f"//{element.get('class')}"

        additional = []
        # for key in element.keys():
        #     if key in ['class', 'index']:
        #         continue
        #     additional.append(f'@{key}="{element.get(key)}"')
        if element.get("resource-id"):
            additional.append(f'@resource-id="{element.get("resource-id")}"')
        if element.get("text"):
            additional.append(f'@text="{element.get("text")}"')
        if element.get("content-desc"):
            additional.append(f'@content-desc="{element.get("content-desc")}"')

        if additional:
            conditions = " and ".join(additional)
            xpath = f"{xpath}[{conditions}]"

        return xpath
    
    def parse_obs(
        self,
        obs,
        height_width=None,
        skip_non_leaf=False,
        attribute_check=False,
        attribute_bbox=False,
    ):
        parsed_obs = []
        parsed_bbox = []
        xpath_list = []

        raw_obs, obs = tee(obs)
        for _, elem in obs:
            parsed_elem = {}

            if not "bounds" in elem.attrib:
                continue

            # xpath
            xpath_list.append(self.generate_xpath(elem))

            # category description
            resource_id = ""
            if "resource-id" in elem.attrib and elem.attrib["resource-id"]:
                resource_desc = elem.attrib["resource-id"]
                resource_id = resource_desc.split("/")[-1]
            if skip_non_leaf and resource_id == "":
                continue

            # class
            class_name = ""
            if "class" in elem.attrib and elem.attrib["class"]:
                class_name = f"{elem.attrib['class']}"
                class_name = class_name.split(".")[-1]

            # detailed description
            content_desc = ""
            if "content-desc" in elem.attrib and (elem.attrib["content-desc"] != ""):
                content_desc = elem.attrib["content-desc"]

            # text
            text_desc = ""
            if "text" in elem.attrib and (elem.attrib["text"] != ""):
                text_desc = elem.attrib["text"]

            # checked
            checked = "false"
            if "checked" in elem.attrib and (elem.attrib["checked"] != ""):
                if elem.attrib["checked"] == "true":
                    checked = "true"
            if "selected" in elem.attrib and (elem.attrib["selected"] != ""):
                if elem.attrib["selected"] == "true":
                    checked = "true"
            if "focused" in elem.attrib and (elem.attrib["focused"] != ""):
                if elem.attrib["focused"] == "true":
                    checked = "true"

            # bbox location
            bounds = elem.attrib["bounds"][1:-1].split("][")
            x1, y1 = map(int, bounds[0].split(","))
            x2, y2 = map(int, bounds[1].split(","))
            # bbox corner cases
            if ("view all" in content_desc) and ("comments" in content_desc):
                x1 = 25
                x2 = 300
            parsed_bbox.append(((x1, y1), (x2, y2)))

            # parsed_elem
            parsed_elem["numeric_tag"] = len(parsed_obs)
            if resource_id != "":
                parsed_elem["resource_id"] = resource_id
            if class_name != "":
                parsed_elem["class"] = class_name
            if content_desc != "":
                parsed_elem["content_description"] = content_desc
            if text_desc != "":
                parsed_elem["text"] = text_desc
            if attribute_check:
                parsed_elem["checked"] = checked
            if attribute_bbox:
                height, width = height_width
                parsed_elem["bbox location"] = (
                    f"(({x1/width:0.2f}, {y1/height:0.2f}), ({x2/width:0.2f}, {y2/height:0.2f}))"
                )
            parsed_obs.append(parsed_elem)

        return parsed_obs, parsed_bbox, xpath_list
    
    def capture_context(self, pre_xml, step_id, sx, sy, ex, ey, duration, action_type="click"):
        # step_id = len(self.steps)
        # Attention: Capture the screenshot and dump the UI hierarchy before the action, as the page may change after the action.
        xml = pre_xml if pre_xml else self.d.dump_hierarchy()  # using the xml delivered to avoid the page change after the action
        parsed_obs, parsed_bbox, xpath_list = self.parse_obs(self.get_viewhierarchy(xml))

        img_path = f"{self.session_dir}{os.sep}step_{step_id+1}.jpg"
        time.sleep(0.5)
        self.d.screenshot(img_path)
        curr_app = self.pre_app
        curr_input = self.pre_input
        self.pre_app = self.d.app_current().get("package", "unknown")  
        self.pre_input = self.get_input_textview()  
        # normalize
        nsx, nsy = sx / MAX_X, sy / MAX_Y
        nex, ney = ex / MAX_X, ey / MAX_Y
        if action_type == "click" and nsy > bottom_threshold / MAX_Y:
            if nsx < 1 / 3:
                action_type = "OVERVIEW"
            elif nsx < 2 / 3:
                action_type = "HOME"
            else:
                action_type = "BACK"
        real_action_type = action_type
        if action_type == "click" or action_type == "long_press":
            has_text = False
            for idx, bbox in enumerate(parsed_bbox):
                (x1, y1), (x2, y2) = bbox
                if x1 <= sx <= x2 and y1 <= sy <= y2:
                    if not has_text:
                        real_action_type = f'{action_type}({idx})'
                    if "content_description" in parsed_obs[idx] and parsed_obs[idx].get("content_description", "") != "":
                        real_action_type = f'{action_type}({idx})'
                        break
                    if "text" in parsed_obs[idx]:
                        has_text = True
                        
        else:
            real_action_type = action_type
        data = {
            "step": step_id,
            "action": real_action_type,
            "duration": round(duration, 3),
            "start_pos": [nsx, nsy],
            "end_pos": [nex, ney],
            "package": curr_app,
            "input": curr_input,
            "observations": parsed_obs,
            "img": img_path,
            "timestamp": time.time()
        }
        self.steps.append(data)
        print(f"step {step_id} : {real_action_type} @ ({nsx:.3f}, {nsy:.3f})")

    def get_input_textview(self):
        edit_views = {}
        try:
            focused_el = self.d(focused=True)
            if focused_el.exists:
                info = focused_el.info
                edit_views = {
                    "resource_name": info.get("resourceName", "UnknownResource"),
                    "text" : info.get("text", ""),
                    "content_desc": info.get("contentDescription", "")
                }
        except Exception as e:
            print(f"Get input text failed: {e}")
        return edit_views
    
    def parse_ts(self, line):
        line = line.decode("utf-8").strip()
        
        # update location cache
        if "ABS_MT_POSITION_X" in line:
            if self.is_pressing:
                self.curr_x = int(line.split()[-1], 16)
                if self.start_x == 0:
                    self.start_x = self.curr_x

        elif "ABS_MT_POSITION_Y" in line:
            if self.is_pressing:
                self.curr_y = int(line.split()[-1], 16)
                if self.start_y == 0:
                    self.start_y = self.curr_y

        if "BTN_TOUCH" in line and "DOWN" in line:
            # record the start time and position
            self.start_time = time.time()
            self.is_pressing = True
            self.pre_xml = self.d.dump_hierarchy()  
            # self.pre_input = self.get_input_textview() 
            # self.start_x, self.start_y = self.curr_x, self.curr_y
        if "BTN_TOUCH" in line and "UP" in line:
            # start new thread to capture context
            end_time = time.time()
            duration = end_time - self.start_time
            end_x, end_y = self.curr_x, self.curr_y
            dist = ((end_x - self.start_x) ** 2 + (end_y - self.start_y) ** 2) ** 0.5
            if dist > 60:  # swipe
                action_type = "swipe"
            elif duration > 1.2:  # long press
                action_type = "long_press"
                print(f"press long time: {duration:.2f} ")
            else:  # 
                action_type = "click"

            threading.Thread(target=self.capture_context, args=(
                self.pre_xml, 
                self.step_id, 
                self.start_x, 
                self.start_y, 
                end_x, 
                end_y, 
                duration, 
                action_type)).start()
            self.step_id += 1
            self.start_x, self.start_y = 0, 0
            self.is_pressing = False

    def parse_keys(self, line):
        line = line.decode("utf-8").strip()
        # search for key events (value 00000001 for down, 00000000 for up)
        if "/dev/input/event3" in line:
            return  # filter out the keyboard
        if "EV_KEY" in line and " DOWN" in line:
            self.pre_xml = self.d.dump_hierarchy()
            key_code = line.split()[-2]
            key_name = self.key_map.get(key_code, f"UNKNOWN_KEY_{key_code}")
            if key_name == "POWER":
                self.complete = False  # press power to stop the trace
            threading.Thread(target=self.capture_context, args=(self.pre_xml, self.step_id, 0, 0, 0, 0, 0, key_name)).start()
            self.step_id += 1

    def run(self):
        # 
        print("start listening...")
        cmd = ["adb", "shell", "getevent", "-lt"]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.proc = proc
        img_path = f"{self.session_dir}{os.sep}step_{self.step_id}.jpg"
        self.d.screenshot(img_path)  
        self.pre_app = self.d.app_current().get("package", "unknown")  
        self.pre_input = self.get_input_textview()  
        for line in iter(self.proc.stdout.readline, b''):
            if self.complete:
                break
            if '/dev/input/event5' in line.decode():
                self.parse_ts(line)
            else:
                self.parse_keys(line)
        self.save()

    def save(self):
        if hasattr(self, 'proc'):
            self.proc.terminate()
        time.sleep(2) 
        if len(self.steps) == 0:
            print("Steps not found")
            os.rmdir(self.session_dir)  
            return
        with open(f"{self.session_dir}{os.sep}trajectory.json", "w", encoding="utf-8") as f:
            json.dump(self.steps, f, indent=4, ensure_ascii=False)
        print(f"\ntrace end。save {len(self.steps)} steps.")

def make_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cato", type=str, default="UnknownCategory", help="task category")
    parser.add_argument("--app", type=str, default="UnknownApp", help="application name")
    parser.add_argument("--task_id", type=str, default="UnknownId", help="task ID")
    return parser.parse_args()

def test():
    # test connection
    with VivoTracker() as tracker:
        print("，...")
        time.sleep(2) 
        pre_xml = tracker.d.dump_hierarchy()
        parsed_obs, parsed_bbox, xpath_list = tracker.parse_obs(tracker.get_viewhierarchy(pre_xml))
        print(f" {len(parsed_obs)} 。")
        print("。")


if __name__ == "__main__":

    args = make_args()
    with VivoTracker(args=args) as tracker:
        tracker.run()
    # test()
    """
    google pixel: com.google.android.apps.nexuslauncher
    sumsung	com.sec.android.app.launcher
            com.samsung.android.onehome	One UI Home
    mi	com.miui.home	MIUI 
    huawei	com.huawei.android.launcher	
    OPPO	com.oppo.launcher	ColorOS 
    vivo	com.bbk.launcher2	Funtouch OS 
    oneplus	com.oneplus.launcher	OnePlus Launcher
    meizu	com.meizu.flyme.launcher	Flyme 
    sony	com.sonyericsson.home	Xperia Home
    LG	com.lg.launcher	LG Home
    nokia	com.android.launcher3	Launcher3
    """
