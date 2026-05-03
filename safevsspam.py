import requests

from config import HF_API_KEY

MODEL = "facebook/bart-large-mnli"

API_URL = f"https://router.huggingface.co/hf-inference/models/{MODEL}"

HEADERS = {"Authorization":f"Bearer {HF_API_KEY}"}

LABELS = ["Spam","Safe"]

def classify_message(message):

    payload = {
        "inputs": message,

        "parameters" : {"candidate_labels" : LABELS}
    }

    response = requests.post(API_URL, headers = HEADERS, json = payload, timeout = 30)

    if response.ok:

        raise RuntimeError(f"API error: {response.status_code}")
    
    data = response.json()

    results = list(zip(data["labels"],data["scores"]))

    return sorted(results,key = lambda x: x[1], reverse = True)

def showresults(message, results):

    label, score = results[0]

    print("Classify Safe vs Spam Messages ")

    print(f"Message:{message}")

    print(f"Your message is {label}({score*100:.1f}%)\n")
    
    if label == "Spam":

        print("\n Be aware of scams and stay mindful!")
    
    else:

        print("Safe! This is true information")

def main():

    print("Classify your messages into safe or spam!")

    print("Type q to quit\n")

    while True:

        msg = input("Enter message:").strip()

        if msg.lower() == "q":

            print("Goodbye!")

            break
        if not msg:

            print("Kindly enter valid messages!\n")

            continue

        try:

            results = classify_message(msg)

            showresults(msg, results)
        
        except Exception as e:

            print(f"Error! {e}")

if __name__ == "__main__":
    main()
