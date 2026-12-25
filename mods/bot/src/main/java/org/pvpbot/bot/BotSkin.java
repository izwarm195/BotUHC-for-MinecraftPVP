package org.pvpbot.bot;

import com.google.common.collect.LinkedHashMultimap;
import com.google.common.collect.Multimap;
import com.mojang.authlib.GameProfile;
import com.mojang.authlib.minecraft.MinecraftSessionService;
import com.mojang.authlib.properties.Property;
import com.mojang.authlib.properties.PropertyMap;
import com.mojang.authlib.yggdrasil.ProfileResult;
import net.minecraft.network.packet.s2c.play.PlayerListS2CPacket;
import net.minecraft.network.packet.s2c.play.PlayerRemoveS2CPacket;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.network.ServerPlayerEntity;
import org.pvpbot.PvpBotMod;

import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.UUID;

/**
 * Copies the first real player's skin (the {@code textures} profile property) onto fake bots so the
 * bot looks like the player. 1.21.11 / authlib 7 port.
 */
public final class BotSkin {
    private static final Map<UUID, Property> TEXTURE_CACHE = new HashMap<>();
    private static final Set<String> LOGGED_MISS = new HashSet<>();

    private BotSkin() {
    }

    private static Property ownerTextures(MinecraftServer server, GameProfile ownerProfile) {
        Property textures = ownerProfile.properties().get("textures").stream().findFirst().orElse(null);
        if (textures != null && textures.value() != null && !textures.value().isEmpty()) {
            return textures;
        }
        textures = TEXTURE_CACHE.get(ownerProfile.id());
        if (textures != null) {
            return textures;
        }
        try {
            // The login GameProfile may not carry textures; ask the session service for the full profile.
            MinecraftSessionService session = server.getApiServices().sessionService();
            ProfileResult result = session.fetchProfile(ownerProfile.id(), true);
            if (result != null && result.profile() != null) {
                Property fetched = result.profile().properties().get("textures").stream().findFirst().orElse(null);
                if (fetched != null && fetched.value() != null && !fetched.value().isEmpty()) {
                    TEXTURE_CACHE.put(ownerProfile.id(), fetched);
                    return fetched;
                }
            }
        } catch (Throwable t) {
            String message = ownerProfile.name() + ": " + t.getClass().getSimpleName() + ": " + t.getMessage();
            if (LOGGED_MISS.add(message)) {
                PvpBotMod.LOGGER.warn("Skin fetch failed for {}", message);
            }
        }
        return null;
    }

    private static Property findOwnerTextures(MinecraftServer server, ServerPlayerEntity bot) {
        for (ServerPlayerEntity player : server.getPlayerManager().getPlayerList()) {
            if (player == bot) {
                continue;
            }
            String name = player.getName().getString();
            if (BotRegistry.isTracked(name)) {
                continue;
            }
            GameProfile profile = player.getGameProfile();
            if (profile == null) {
                continue;
            }
            Property textures = ownerTextures(server, profile);
            if (textures != null) {
                return textures;
            }
        }
        return null;
    }

    /**
     * Replaces the bot's GameProfile with one carrying the owner's textures property (same id/name).
     * Returns true when the profile changed. Does not notify clients.
     */
    public static boolean applyProfile(MinecraftServer server, ServerPlayerEntity bot) {
        if (server == null || bot == null || !bot.isAlive()) {
            return false;
        }
        try {
            GameProfile botProfile = bot.getGameProfile();
            if (botProfile == null) {
                return false;
            }
            Property ownerTextures = findOwnerTextures(server, bot);
            if (ownerTextures == null) {
                String key = bot.getName().getString() + "/no-owner-textures";
                if (LOGGED_MISS.add(key)) {
                    PvpBotMod.LOGGER.info("Skin sync waiting: no textures on a real player yet");
                }
                return false;
            }
            Property current = botProfile.properties().get("textures").stream().findFirst().orElse(null);
            if (current != null && ownerTextures.value().equals(current.value())) {
                return false;
            }

            // PropertyMap copies its backing map at construction time, so it must be populated before creation;
            // mutating a fresh PropertyMap throws UnsupportedOperationException.
            Multimap<String, Property> mutable = LinkedHashMultimap.create();
            mutable.putAll(botProfile.properties());
            mutable.removeAll("textures");
            mutable.put("textures", new Property("textures", ownerTextures.value(), ownerTextures.signature()));
            GameProfile newProfile = new GameProfile(botProfile.id(), botProfile.name(), new PropertyMap(mutable));
            if (bot instanceof GameProfileSetter setter) {
                setter.pvpbot$setGameProfile(newProfile);
            } else {
                String key = bot.getName().getString() + "/no-profile-setter";
                if (LOGGED_MISS.add(key)) {
                    PvpBotMod.LOGGER.warn("Skin sync failed: profile setter not applied");
                }
                return false;
            }
            return true;
        } catch (Throwable t) {
            String key = bot.getName().getString() + "/" + t.getClass().getSimpleName();
            if (LOGGED_MISS.add(key)) {
                PvpBotMod.LOGGER.warn("Skin sync error for {}", bot.getName().getString(), t);
            }
            return false;
        }
    }

    /** Called every tick for tracked bots: apply the profile if needed and refresh clients' tab-list entry. */
    public static void sync(MinecraftServer server, ServerPlayerEntity bot) {
        if (server == null || bot == null || !bot.isAlive()) {
            return;
        }
        if (!applyProfile(server, bot)) {
            return;
        }
        try {
            UUID id = bot.getGameProfile().id();
            PlayerRemoveS2CPacket removePacket = new PlayerRemoveS2CPacket(List.of(id));
            PlayerListS2CPacket addPacket = new PlayerListS2CPacket(PlayerListS2CPacket.Action.ADD_PLAYER, bot);
            for (ServerPlayerEntity viewer : server.getPlayerManager().getPlayerList()) {
                if (viewer == bot || viewer.networkHandler == null) {
                    continue;
                }
                viewer.networkHandler.sendPacket(removePacket);
                viewer.networkHandler.sendPacket(addPacket);
            }
            PvpBotMod.LOGGER.info("Copied skin of {} to {}", ownerName(server, bot), bot.getName().getString());
        } catch (Throwable t) {
            String key = bot.getName().getString() + "/" + t.getClass().getSimpleName();
            if (LOGGED_MISS.add(key)) {
                PvpBotMod.LOGGER.warn("Skin sync error for {}", bot.getName().getString(), t);
            }
        }
    }

    private static String ownerName(MinecraftServer server, ServerPlayerEntity bot) {
        for (ServerPlayerEntity player : server.getPlayerManager().getPlayerList()) {
            if (player == bot) {
                continue;
            }
            String name = player.getName().getString();
            if (BotRegistry.isTracked(name)) {
                continue;
            }
            return name;
        }
        return "?";
    }
}
