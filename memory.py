from datetime import datetime
import json
import os

from dotenv import load_dotenv

load_dotenv()

CHAT_FOLDER = os.getenv("CHAT_FOLDER")

#save chat in a file
def save_chat(path,message):
    os.makedirs(CHAT_FOLDER, exist_ok=True)
    if path is None:
        file_name = datetime.now().strftime("%Y%m%d_%H%M%S") + ".json"
        path = os.path.join(CHAT_FOLDER, file_name)

    data = {
        "title":message[0]["content"][:40],
        "updated":datetime.now().strftime("%Y%m%d_%H%M%S"),
        "messages":message
    }
    #write a temp file first , then replace the original file to avoid data loss
    temp_path = path + ".tmp"
    with open(temp_path,"w",encoding="utf-8") as f:
        json.dump(data,f,indent=4)
    os.replace(temp_path,path)

    return path
#Load chats 
def load_chat(path):
    with open(path,"r", encoding="utf-8") as f:
        data = json.load(f)
    
    return data

#List saved chats, most recently used first 
def list_chats():
    if not os.path.exists(CHAT_FOLDER):
        return []

    chats = []
    for chat_file_name in os.listdir(CHAT_FOLDER):
        if not chat_file_name.endswith(".json"):
            continue

        path = os.path.join(CHAT_FOLDER, chat_file_name)
        data = load_chat(path)
        if data is None:
            print(f"Skipped unreadable file {chat_file_name}")
            continue
        chats.append({
            "path": path,
            "title": data.get("title"),
            "updated": data.get("updated"),
            "count": len(data.get("messages", []))
        })
    chats.sort(key=lambda chat:chat["updated"], reverse=True)
    return chats