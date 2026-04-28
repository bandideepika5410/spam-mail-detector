"""
Dataset Generator for SMS Spam Collection
Simulates the UCI SMS Spam Collection dataset structure.
In production, download the real dataset from:
https://archive.ics.uci.edu/ml/datasets/SMS+Spam+Collection
"""

import pandas as pd
import random
import os

random.seed(42)

HAM_MESSAGES = [
    "Hey, are you free tonight for dinner?",
    "I'll be there in 10 minutes, stuck in traffic",
    "Can you pick up some milk on your way home?",
    "Happy birthday! Hope you have a great day",
    "Meeting postponed to 3pm, is that okay?",
    "Did you watch the game last night? Amazing match!",
    "I'm running a bit late, start without me",
    "Thanks for helping me yesterday, really appreciated",
    "Let me know when you reach home safely",
    "Do you want to grab coffee tomorrow morning?",
    "The project deadline has been moved to Friday",
    "Your package has been delivered to the front door",
    "Can we reschedule our call to next week?",
    "I just got back from the gym, feeling great",
    "Please send me the report when you get a chance",
    "Are you joining us for the team lunch today?",
    "I finished reading that book you recommended",
    "Dad's birthday is next Saturday, don't forget",
    "The wifi password is written on the router",
    "Movie starts at 7pm, let's meet at 6:30",
    "Your interview is confirmed for Monday at 10am",
    "I'll call you when I land at the airport",
    "Can you check if I left my keys at your place?",
    "The weather looks nice this weekend for hiking",
    "Just checking in, how are you feeling today?",
    "Reminder: dentist appointment tomorrow at 2pm",
    "We're having a small get-together on Sunday",
    "Your car service is ready for pickup",
    "I got promoted! Let's celebrate this weekend",
    "Please don't forget to bring the documents",
    "The kids' school play is at 6pm on Thursday",
    "I sent you the files over email, check inbox",
    "Are you watching the election results tonight?",
    "Lunch box is in the fridge, heat it up",
    "Can you help me move this Saturday morning?",
    "Just saw your sister at the grocery store",
    "The library book is due back tomorrow",
    "I'm at the hospital, everything is fine though",
    "Don't forget we have yoga class at 8am",
    "Your teacher called, says you're doing well",
    "I booked the restaurant for 7:30pm Saturday",
    "The flight lands at 9pm, can you pick me up?",
    "Happy anniversary! Can't believe it's been 5 years",
    "Please water the plants while I'm away",
    "The electricity bill is due this week",
    "I'm studying for finals, call you after",
    "Road is blocked, take the alternate route",
    "The baby said her first word today!",
    "I'll be working from home tomorrow",
    "Your mom called, call her back when free",
]

SPAM_MESSAGES = [
    "WINNER!! You have been selected to receive a $1000 gift card. Call NOW 0800-123-4567",
    "Congratulations! You've won a FREE iPhone. Click here to claim: bit.ly/win-iphone",
    "URGENT: Your account has been suspended. Verify now at suspicious-link.com",
    "FREE ringtone! Text YES to 80808. Only $9.99/week. Unsubscribe: text STOP",
    "You have been pre-approved for a $5000 loan! No credit check needed. Apply now",
    "CLAIM your FREE holiday worth £1000. Reply YES to this message immediately",
    "As a valued customer, you have been selected for our EXCLUSIVE offer. Call 0845-123456",
    "Your mobile number has won the GRAND PRIZE in our lottery. Send SSN to claim",
    "HOT singles in your area want to meet you! Visit adultdating.com/free-trial",
    "Get 70% discount on all medications! No prescription needed. Order now",
    "ALERT: Suspicious activity on your account. Verify credentials: phishing-site.ru",
    "Work from home and earn $5000/week! No experience needed. Join now",
    "Congratulations! Your number was randomly selected. You WON $50,000. Reply CLAIM",
    "Special offer just for you! Buy 1 get 3 FREE on all supplements. Limited time",
    "FINAL NOTICE: Your warranty is about to expire. Call 1-888-555-0000 immediately",
    "You owe outstanding debt. To avoid legal action, call 0800-DEBT-FREE now",
    "Meet local singles FREE! Join our dating site with 10 million+ members",
    "Earn money fast! Join our MLM team and make $10,000 in your first month",
    "BREAKING: Celebrity diet secret revealed. Lose 30lbs in 30 days guaranteed",
    "Your PayPal account is at risk. Confirm your details at paypal-verify.xyz",
    "FREE gift for completing our survey! Click: survey-spam.com/win-prize",
    "Exclusive deal for mobile subscribers! 500 free texts, reply YES to activate",
    "You qualify for a student loan forgiveness program. Act before deadline expires",
    "CASINO BONUS: Get $500 free chips! No deposit required. Play now!",
    "IMPORTANT UPDATE REQUIRED: Your device is infected. Download cleaner app now",
    "Make money online with crypto! Join thousands who earn $1000 daily",
    "Congratulations on your selection! Visit our site to collect your reward",
    "SMS services have been renewed. To cancel and avoid $14.99 charge, reply STOP",
    "You've been chosen to test our new app! Get paid $50/hour from home",
    "LAST CHANCE: Claim your prize before it expires. Don't miss out!",
    "CHEAP Viagra and Cialis! No prescription needed. Discreet shipping worldwide",
    "Your credit score can be improved! Get approved for any loan. Call now",
    "Congratulations! Mobile number selected for $10,000 weekly draw. Reply WIN",
    "Join our investment club! Guaranteed 200% returns in just 30 days",
    "FREE Netflix subscription for life! Just verify your phone at our site",
    "SECURITY ALERT from Apple: Your ID will be locked. Verify: apple-id-check.net",
    "Win a brand new car! Enter our sweepstakes - absolutely FREE to enter",
    "Hot deals on designer brands up to 90% off! Shop at discountbrands.scam",
    "Your Amazon order is on hold. Update payment: amazon-payment-update.xyz",
    "Lose weight FAST with our miracle pill! Doctor endorsed. Order now",
    "Claim your $200 cash reward. Only available for 24 hours. Act fast!",
    "EXCLUSIVE MEMBER OFFER: You've earned reward points. Redeem at our site",
    "Make $3000 weekly from your phone! Easy setup, no investment required",
    "Your bank account has been compromised. Call 0800-BANK-SAFE immediately",
    "FREE trial membership. Only pay $1 today, cancel anytime. Join now",
    "Earn airline miles FAST! Apply for our no-annual-fee credit card today",
    "PRIZE NOTIFICATION: You are today's lucky winner. Collect winnings now",
    "Your subscription renews in 24 hours for $99. Cancel: subscriptions-cancel.biz",
    "Special medication discounts! 80% off prescriptions. No doctor visit needed",
    "Join our WhatsApp group to get daily stock tips and become a millionaire",
]

def generate_dataset(n_ham=3500, n_spam=1000, save_path="data/spam_dataset.csv"):
    """Generate a synthetic SMS spam dataset similar to UCI SMS Spam Collection."""
    
    ham_data = []
    for i in range(n_ham):
        base = HAM_MESSAGES[i % len(HAM_MESSAGES)]
        variations = [
            base,
            base + " Thanks!",
            base.lower(),
            "Hey! " + base,
            base + " Let me know.",
            "Just wanted to say: " + base,
        ]
        ham_data.append({"label": "ham", "message": variations[i % len(variations)]})
    
    spam_data = []
    for i in range(n_spam):
        base = SPAM_MESSAGES[i % len(SPAM_MESSAGES)]
        variations = [
            base,
            base.upper(),
            "ATTENTION! " + base,
            base + " Reply NOW!",
            base + " Offer expires today!!!",
            "*** " + base + " ***",
        ]
        spam_data.append({"label": "spam", "message": variations[i % len(variations)]})
    
    df = pd.DataFrame(ham_data + spam_data)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df.to_csv(save_path, index=False)
    print(f"Dataset saved to {save_path}")
    print(f"Total samples: {len(df)}")
    print(f"Ham: {len(df[df['label']=='ham'])}, Spam: {len(df[df['label']=='spam'])}")
    return df

if __name__ == "__main__":
    generate_dataset()
