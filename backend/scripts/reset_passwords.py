"""
Script to reset user passwords for testing
"""
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.core.database import get_engine, get_db
from app.models.user import User
from app.services.auth import hash_password, verify_password
from datetime import datetime

def reset_user_passwords():
    """Reset passwords for all test users"""
    engine = get_engine()
    db = next(get_db())
    
    # Users with their new passwords
    users_to_reset = [
        {"username": "admin.user", "email": "admin@bank.com", "password": "admin123"},
        {"username": "approver.user", "email": "approver@bank.com", "password": "approver123"},
        {"username": "john.doe", "email": "john.doe@bank.com", "password": "user123"},
        {"username": "jane.smith", "email": "jane.smith@bank.com", "password": "user123"},
    ]
    
    reset_count = 0
    notfound_count = 0
    
    for user_data in users_to_reset:
        # Find user by username or email
        user = db.query(User).filter(
            (User.USERNAME == user_data["username"]) | (User.EMAIL == user_data["email"])
        ).first()
        
        if not user:
            print(f"❌ User not found: {user_data['username']}")
            notfound_count += 1
            continue
        
        # Generate new password hash
        new_hash = hash_password(user_data["password"])
        
        # Test the new hash immediately
        if not verify_password(user_data["password"], new_hash):
            print(f"⚠️  Warning: Password verification failed immediately after hashing for {user_data['username']}")
            print(f"   This suggests an issue with the hash_password or verify_password functions")
            continue
        
        # Update password
        user.PASSWORD_HASH = new_hash
        user.UPDATED_DATE = datetime.now()
        
        print(f"✅ Reset password for: {user_data['username']} (email: {user_data['email']})")
        print(f"   New hash: {new_hash[:50]}...")
        reset_count += 1
    
    try:
        db.commit()
        print(f"\n✅ Successfully reset {reset_count} passwords")
        if notfound_count > 0:
            print(f"⚠️  {notfound_count} users not found")
        
        print(f"\n🔑 Test credentials:")
        print(f"   admin.user / admin123")
        print(f"   approver.user / approver123")
        print(f"   john.doe / user123")
        print(f"   jane.smith / user123")
        
    except Exception as e:
        print(f"❌ Error committing changes: {str(e)}")
        db.rollback()
        raise

if __name__ == "__main__":
    print("🔄 Resetting user passwords...\n")
    reset_user_passwords()
    print("\n✅ Done!")
