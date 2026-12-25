package org.pvpbot.mixin;

import com.mojang.authlib.GameProfile;
import net.minecraft.network.ClientConnection;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.network.ConnectedClientData;
import net.minecraft.server.network.ServerPlayerEntity;
import net.minecraft.server.PlayerManager;
import org.pvpbot.bot.BotRegistry;
import org.pvpbot.bot.BotSkin;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/**
 * Gives fake players the owner's skin BEFORE the player-list entry is broadcast on join.
 * Otherwise the first ADD_PLAYER packet carries a texture-less profile and the client caches that PlayerInfo
 * on the freshly spawned remote player entity, which is never refreshed by a later remove/add.
 */
@Mixin(PlayerManager.class)
public class PlayerManagerMixin {
    @Inject(method = "onPlayerConnect", at = @At("HEAD"))
    private void pvpbot$applySkinBeforeJoin(ClientConnection connection, ServerPlayerEntity player,
                                            ConnectedClientData cookie, CallbackInfo ci) {
        try {
            if (player == null) {
                return;
            }
            GameProfile profile = player.getGameProfile();
            if (profile == null) {
                return;
            }
            String name = profile.name();
            boolean isBot = player.getClass().getName().startsWith("carpet.patches.")
                    || BotRegistry.isTracked(name);
            if (!isBot) {
                return;
            }
            MinecraftServer server = player.getEntityWorld().getServer();
            if (server != null) {
                BotSkin.applyProfile(server, player);
            }
        } catch (Throwable ignored) {
        }
    }
}
