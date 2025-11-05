"""
MySQL Database Setup with Password
"""
import mysql.connector
from mysql.connector import Error
import getpass

def create_database_with_password():
    """Create MySQL database with password authentication"""
    
    print("🏥 MySQL Database Setup for Medical Chatbot")
    print("=" * 50)
    
    # Get MySQL credentials
    root_password = getpass.getpass("Enter MySQL root password: ")
    
    try:
        # Connect to MySQL
        connection = mysql.connector.connect(
            host='localhost',
            user='root',
            password=root_password
        )
        
        if connection.is_connected():
            print("✅ Connected to MySQL server")
            cursor = connection.cursor()
            
            # Create database
            cursor.execute("CREATE DATABASE IF NOT EXISTS medchatbot")
            print("✅ Database 'medchatbot' created successfully")
            
            # Show current database URL format
            print("\n📝 Update your .env file with this URL:")
            print(f"DATABASE_URL=mysql+aiomysql://root:{root_password}@localhost:3306/medchatbot")
            print(f"DATABASE_URL_SYNC=mysql+pymysql://root:{root_password}@localhost:3306/medchatbot")
            
            print("\n🎉 Database setup completed!")
            return True
            
    except Error as e:
        print(f"❌ Error: {e}")
        print("Please check your MySQL password and try again")
        return False
        
    finally:
        if connection and connection.is_connected():
            cursor.close()
            connection.close()

def update_env_file():
    """Update .env file with user's password"""
    
    print("\n🔧 Updating .env file...")
    password = getpass.getpass("Enter your MySQL root password to update .env: ")
    
    try:
        # Read current .env
        with open('.env', 'r') as f:
            content = f.read()
        
        # Update password
        content = content.replace('your_password', password)
        
        # Write back
        with open('.env', 'w') as f:
            f.write(content)
        
        print("✅ .env file updated successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Error updating .env: {e}")
        print("Please manually update the password in .env file")
        return False

if __name__ == "__main__":
    print("Choose an option:")
    print("1. Create database only")
    print("2. Update .env file only") 
    print("3. Both (recommended)")
    
    choice = input("Enter your choice (1/2/3): ").strip()
    
    if choice in ['1', '3']:
        create_database_with_password()
    
    if choice in ['2', '3']:
        update_env_file()
    
    print("\n🚀 Next steps:")
    print("1. Make sure .env file has correct password")
    print("2. Run: pip install -r requirements_simple.txt")
    print("3. Run: uvicorn app.main:app --reload")