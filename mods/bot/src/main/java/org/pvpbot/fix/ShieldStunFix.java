package org.pvpbot.fix;

import net.minecraft.component.DataComponentTypes;
import net.minecraft.component.type.BlocksAttacksComponent;
import net.minecraft.component.type.WeaponComponent;
import net.minecraft.entity.Entity;
import net.minecraft.entity.damage.DamageSource;
import net.minecraft.entity.player.PlayerEntity;
import net.minecraft.item.ItemStack;
import net.minecraft.server.world.ServerWorld;
import org.pvpbot.PvpBotMod;

/**
 * Restores axe shield-stun when vanilla skipped it because the attacker was using an item.
 *
 * <p>Vanilla 1.21.11 {@code LivingEntity.getWeaponDisableBlockingForSeconds()} returns 0 unless
 * {@code getWeaponStack() == getActiveOrMainHandStack()}. While the attacker is using any item the active
 * stack is that item (shield in the off-hand, food, potion, bow, ...), so a main-hand axe hit is blocked
 * normally but never starts the 5 s shield cooldown.
 *
 * <p>Called from {@code LivingEntity.getDamageBlockedAmount} (after vanilla's own {@code takeShieldHit} ran).
 * A fully blocked hit skips the hurt path, so a Fabric AFTER_DAMAGE listener never fires for it. If the
 * victim is still blocking at this point, the cooldown is applied directly from the attacker's main-hand weapon.
 */
public final class ShieldStunFix {
    private ShieldStunFix() {
    }

    public static void afterBlocked(ServerWorld world, PlayerEntity victim, DamageSource source) {
        // Vanilla already disabled the shield (takeShieldHit applied the cooldown) -> nothing left to do.
        if (!victim.isBlocking()) {
            return;
        }
        Entity attackerEntity = source.getAttacker();
        if (!(attackerEntity instanceof PlayerEntity attacker)) {
            return;
        }
        ItemStack weapon = attacker.getMainHandStack();
        WeaponComponent weaponComponent = weapon.get(DataComponentTypes.WEAPON);
        if (weaponComponent == null || weaponComponent.disableBlockingForSeconds() <= 0.0f) {
            return;
        }
        ItemStack shield = victim.getBlockingItem();
        if (shield == null) {
            return;
        }
        BlocksAttacksComponent blocksAttacks = shield.get(DataComponentTypes.BLOCKS_ATTACKS);
        if (blocksAttacks == null) {
            return;
        }
        blocksAttacks.applyShieldCooldown(world, victim, weaponComponent.disableBlockingForSeconds(), shield);
        PvpBotMod.LOGGER.info("[shield] axe shield-stun (offhand fix): {} ({}) -> {} ({}s)",
                attacker.getName().getString(), weapon.getName().getString(), victim.getName().getString(),
                weaponComponent.disableBlockingForSeconds());
    }
}
