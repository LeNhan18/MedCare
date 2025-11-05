"""
Simple MySQL setup for Medical Chatbot
"""
import mysql.connector
from mysql.connector import Error

def setup_mysql():
    """Setup MySQL database and user"""
    
    print("🏥 Setting up MySQL for Medical Chatbot...")
    
    # Get MySQL root password
    root_password = input("Enter MySQL root password (press Enter if no password): ").strip()
    
    try:
        # Connect to MySQL
        connection = mysql.connector.connect(
            host='localhost',
            user='root',
            password=root_password
        )
        
        if connection.is_connected():
            cursor = connection.cursor()
            
            # Create database
            cursor.execute("CREATE DATABASE IF NOT EXISTS medchatbot")
            print("✅ Database 'medchatbot' created")
            
            # Create user (optional - you can use root)
            try:
                cursor.execute("CREATE USER IF NOT EXISTS 'medchatbot'@'localhost' IDENTIFIED BY 'medchatbot123'")
                cursor.execute("GRANT ALL PRIVILEGES ON medchatbot.* TO 'medchatbot'@'localhost'")
                cursor.execute("FLUSH PRIVILEGES")
                print("✅ User 'medchatbot' created with password 'medchatbot123'")
                
                print("\n🎉 MySQL setup completed!")
                print("You can use either:")
                print("1. root user (no password needed if you didn't set one)")
                print("2. medchatbot user with password: medchatbot123")
                
            except Error as e:
                if "already exists" in str(e):
                    print("ℹ️ User 'medchatbot' already exists")
                else:
                    print(f"⚠️ Could not create user: {e}")
                    print("You can use root user instead")
            
    except Error as e:
        print(f"❌ Error connecting to MySQL: {e}")
        print("Make sure MySQL is installed and running")
        return False
        
    finally:
        if connection.is_connected():
            cursor.close()
            connection.close()
    
    return True

if __name__ == "__main__":
    success = setup_mysql()
    
    if success:
        print("\nNext steps:")
        print("1. Update .env file with your database credentials") 
        print("2. Run: python -m pip install -r requirements.txt")
        print("3. Run: uvicorn app.main:app --reload")
    else:
        print("\nPlease fix MySQL connection issues and try again")