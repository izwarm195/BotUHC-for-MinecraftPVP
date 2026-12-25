package org.pvpbot.mixin;

import net.minecraft.entity.LivingEntity;
import net.minecraft.server.world.ServerWorld;
import org.pvpbot.PvpBotMod;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/**
 * Removes the vanilla 1.21.11 shield-block recoil on the attacker.
 *
 * <p>Paper / the training servers drop the attacker knockback together with the blocked damage tick.
 * In vanilla 1.21.11 LivingEntity.takeShieldHit still calls knockback(attacker), which pushed the
 * neural bot away on every sword/axe hit that landed on a shield and broke its shield-break follow-up.
 * PlayerEntity.takeShieldHit still runs its own shield-disable cooldown after super.takeShieldHit,
 * so cancelling only this base method keeps axe shield disabling intact.
 */
@Mixin(LivingEntity.class)
public abstract class ShieldAttackerKnockbackMixin {
    @Inject(method = "takeShieldHit", at = @At("HEAD"), cancellable = true)
    private void pvpbot$skipAttackerKnockback(ServerWorld world, LivingEntity attacker, CallbackInfo ci) {
        LivingEntity defender = (LivingEntity) (Object) this;
        PvpBotMod.LOGGER.debug("[shield] attacker knockback suppressed: {} ({}) -> {}",
                attacker.getName().getString(), attacker.getMainHandStack().getName().getString(),
                defender.getName().getString());
        ci.cancel();
    }
}
