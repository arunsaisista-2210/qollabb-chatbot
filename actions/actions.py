# actions.py
import requests
from rasa_sdk import Action, Tracker
from rasa_sdk.executor import CollectingDispatcher
from textblob import TextBlob

QOLLABB_API = "https://api.qollabb.com/v1/orders"
API_KEY = "QOLLABB_API_KEY"  # loaded from env in production


class ActionFetchOrderStatus(Action):
    def name(self):
        return "action_fetch_order_status"

    def run(
        self,
        dispatcher: CollectingDispatcher,
        tracker: Tracker,
        domain,
    ):
        order_id = tracker.get_slot("order_id")
        user_msg = tracker.latest_message.get("text", "")

        # 1. Sentiment check — escalate if customer is frustrated
        polarity = TextBlob(user_msg).sentiment.polarity
        if polarity < -0.4:
            dispatcher.utter_message(
                "I understand this is frustrating. Connecting you to an agent now."
            )
            return [{"event": "followup", "name": "action_handoff_to_agent"}]

        # 2. Otherwise, call the CRM / order API
        r = requests.get(
            f"{QOLLABB_API}/{order_id}",
            headers={"Authorization": f"Bearer {API_KEY}"},
        )
        if r.status_code == 200:
            data = r.json()
            dispatcher.utter_message(
                f"Your order {order_id} is currently: {data['status']}. "
                f"Expected delivery: {data['eta']}."
            )
        else:
            dispatcher.utter_message(
                "I could not find that order. Could you re-check the order ID?"
            )
        return []
