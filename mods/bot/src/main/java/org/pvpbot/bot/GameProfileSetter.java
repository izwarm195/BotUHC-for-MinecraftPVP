package org.pvpbot.bot;

import com.mojang.authlib.GameProfile;

/** Duck interface implemented by {@code PlayerEntityGameProfileMixin} so {@link BotSkin} can replace a bot's profile. */
public interface GameProfileSetter {
    void pvpbot$setGameProfile(GameProfile profile);
}
