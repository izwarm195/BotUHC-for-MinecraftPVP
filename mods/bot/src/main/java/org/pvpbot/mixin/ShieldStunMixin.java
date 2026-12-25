package org.pvpbot.mixin;

import net.minecraft.entity.LivingEntity;
import net.minecraft.entity.damage.DamageSource;
import net.minecraft.entity.player.PlayerEntity;
import net.minecraft.registry.tag.DamageTypeTags;
import net.minecraft.server.world.ServerWorld;
import org.pvpbot.PvpBotMod;
import org.pvpbot.fix.ShieldStunFix;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

/**
 * Paper's skip-vanilla-damage-tick-when-shield-blocked, including Carpet fake players.
 *
 * <p>When a shield fully blocks a hit, restore the pre-hit invulnerability state and suppress the
 * damage tick before vanilla hurt/knockback handling runs. This applies to real players and to
 * Carpet's fake player (the test-map bot), whose shield otherwise still got vanilla i-frames and
 * knockback. Axe shield disabling still happens earlier in getDamageBlockedAmount, so it is
 * intentionally not skipped here: an axe hit on a blocking shield always starts the 5 second shield
 * cooldown, even if the attacker hit during the defender's i-frames.
 */
@Mixin(LivingEntity.class)
public abstract class ShieldStunMixin {
    @Shadow
    protected float lastDamageTaken;

    @Unique
    private boolean pvpbot$playerDefender;

    @Unique
    private boolean pvpbot$stunnedBlock;

    @Unique
    private int pvpbot$invulnerableBefore;

    @Unique
    private float pvpbot$lastDamageTakenBefore;

    @Inject(method = "damage", at = @At("HEAD"))
    private void pvpbot$beforeDamage(ServerWorld world, DamageSource source, float amount,
                                     CallbackInfoReturnable<Boolean> cir) {
        this.pvpbot$stunnedBlock = false;
        this.pvpbot$playerDefender = (Object) this instanceof PlayerEntity;
        this.pvpbot$invulnerableBefore = ((TimeUntilRegenAccessor) (Object) this).getPvpbotTimeUntilRegen();
        this.pvpbot$lastDamageTakenBefore = this.lastDamageTaken;
    }

    @Inject(method = "getDamageBlockedAmount", at = @At("RETURN"))
    private void pvpbot$captureBlocked(ServerWorld world, DamageSource source, float amount,
                                       CallbackInfoReturnable<Float> cir) {
        if (!this.pvpbot$playerDefender) {
            return;
        }
        float blocked = cir.getReturnValue();
        if (blocked <= 0.0F) {
            return;
        }
        float damageAfterBlocking = amount - blocked;
        boolean absorbedByIFrames = this.pvpbot$invulnerableBefore > 10
                && !source.isIn(DamageTypeTags.BYPASSES_COOLDOWN)
                && damageAfterBlocking <= this.pvpbot$lastDamageTakenBefore;
        this.pvpbot$stunnedBlock = damageAfterBlocking <= 0.0F && !absorbedByIFrames;
        if (this.pvpbot$stunnedBlock) {
            PvpBotMod.LOGGER.debug("[shield] shield stun: {} blocked={} amount={}", this, blocked, amount);
        }
        // Runs after vanilla's takeShieldHit (which applies the cooldown when the attacker's active item is
        // the axe). If the shield is still up, the attack was made while the attacker was using an item:
        // re-apply the main-hand axe cooldown here because a fully blocked hit never reaches AFTER_DAMAGE.
        if (blocked > 0.0F) {
            ShieldStunFix.afterBlocked(world, (PlayerEntity) (Object) this, source);
        }
    }

    @Inject(method = "damage", at = @At(value = "INVOKE",
            target = "Lnet/minecraft/entity/LivingEntity;applyDamage(Lnet/minecraft/server/world/ServerWorld;Lnet/minecraft/entity/damage/DamageSource;F)V",
            ordinal = 1, shift = At.Shift.AFTER), cancellable = true)
    private void pvpbot$skipDamageTick(ServerWorld world, DamageSource source, float amount,
                                       CallbackInfoReturnable<Boolean> cir) {
        if (this.pvpbot$stunnedBlock) {
            ((TimeUntilRegenAccessor) (Object) this).setPvpbotTimeUntilRegen(this.pvpbot$invulnerableBefore);
            this.lastDamageTaken = this.pvpbot$lastDamageTakenBefore;
            cir.setReturnValue(false);
        }
    }
}
