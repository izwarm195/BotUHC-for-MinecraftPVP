package org.pvpbot.mixin;

import com.mojang.authlib.GameProfile;
import net.minecraft.entity.player.PlayerEntity;
import org.pvpbot.bot.GameProfileSetter;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Mutable;
import org.spongepowered.asm.mixin.Shadow;

/** Lets {@link org.pvpbot.bot.BotSkin} swap a fake player's private final GameProfile for one carrying the owner's skin textures. */
@Mixin(PlayerEntity.class)
public abstract class PlayerEntityGameProfileMixin implements GameProfileSetter {
    @Shadow
    @Final
    @Mutable
    private GameProfile gameProfile;

    @Override
    public void pvpbot$setGameProfile(GameProfile profile) {
        this.gameProfile = profile;
    }
}
