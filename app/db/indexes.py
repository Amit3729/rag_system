async def create_indexes(db):
    await db.users.create_index("email", unique= True)

    await db.rooms.create_index("user_id")
    
    await db.messages.create_index("room_id")

    await db.messages.create_index(
        [("room_id", 1) , ("created_at", 1)]
    )


    await db.refresh_tokens.create_index("user_id")
    await db.refresh_tokens.create_index("token", unique= True)
    