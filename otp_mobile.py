from flask import Flask, request, jsonify
import random
import redis
from twilio.rest import Client
import os
import time

app = Flask(__name__)

# Configure Redis connection
redis_client = redis.StrictRedis(host='localhost', port=6379, db=0, decode_responses=True)

# Twilio config - replace with your actual credentials
TWILIO_ACCOUNT_SID = os.getenv('TWILIO_ACCOUNT_SID')
TWILIO_AUTH_TOKEN = os.getenv('TWILIO_AUTH_TOKEN')
TWILIO_PHONE_NUMBER = os.getenv('TWILIO_PHONE_NUMBER')
twilio_client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)

OTP_EXPIRATION_SECONDS = 300  # 5 minutes

def generate_otp(length=6):
    return ''.join([str(random.randint(0, 9)) for _ in range(length)])

@app.route('/request-otp', methods=['POST'])
def request_otp():
    data = request.json
    mobile_number = data.get('mobile_number')

    if not mobile_number:
        return jsonify({'error': 'Mobile number is required'}), 400

    otp = generate_otp()
    redis_key = f'otp:{mobile_number}'

    # Save OTP in Redis with expiration
    redis_client.setex(redis_key, OTP_EXPIRATION_SECONDS, otp)

    # Send OTP via Twilio SMS
    try:
        message = twilio_client.messages.create(
            body=f'Your OTP code is {otp}',
            from_=TWILIO_PHONE_NUMBER,
            to=mobile_number
        )
    except Exception as e:
        return jsonify({'error': f'Failed to send SMS: {str(e)}'}), 500

    return jsonify({'message': 'OTP sent successfully'})

@app.route('/verify-otp', methods=['POST'])
def verify_otp():
    data = request.json
    mobile_number = data.get('mobile_number')
    entered_otp = data.get('otp')

    if not mobile_number or not entered_otp:
        return jsonify({'error': 'Mobile number and OTP are required'}), 400

    redis_key = f'otp:{mobile_number}'
    stored_otp = redis_client.get(redis_key)

    if stored_otp is None:
        return jsonify({'error': 'OTP expired or not found'}), 400

    if entered_otp == stored_otp:
        # OTP is valid; delete it to prevent reuse
        redis_client.delete(redis_key)
        return jsonify({'message': 'OTP verified successfully'})
    else:
        return jsonify({'error': 'Invalid OTP'}), 400

if __name__ == '__main__':
    app.run(debug=True)
