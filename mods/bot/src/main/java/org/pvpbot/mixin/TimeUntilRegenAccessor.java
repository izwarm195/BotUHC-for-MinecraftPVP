package org.pvpbot.mixin;

import net.minecraft.entity.Entity;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Accessor;

/** Exposes {@code Entity.timeUntilRegen} (inherited by LivingEntity but declared on Entity). */
@Mixin(Entity.class)
public interface TimeUntilRegenAccessor {
    @Accessor("timeUntilRegen")
    int getPvpbotTimeUntilRegen();

    @Accessor("timeUntilRegen")
    void setPvpbotTimeUntilRegen(int value);
}
