package pl.pvp.recorder.mixin;

import net.minecraft.client.MinecraftClient;
import net.minecraft.client.network.ClientPlayNetworkHandler;
import net.minecraft.entity.Entity;
import net.minecraft.entity.player.PlayerEntity;
import net.minecraft.network.packet.s2c.play.EntityDamageS2CPacket;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import pl.pvp.recorder.AutoBattle;

/**
 * Sees which player damaged the local (bot) player. The server sends this packet for every damage
 * instance, including hits from projectiles whose direct entity is the arrow and whose cause entity
 * is the shooter.
 */
@Mixin(ClientPlayNetworkHandler.class)
public class ClientPlayNetworkHandlerMixin {
    @Inject(method = "onEntityDamage", at = @At("HEAD"))
    private void pvprecorder$onEntityDamage(EntityDamageS2CPacket packet, CallbackInfo ci) {
        MinecraftClient mc = MinecraftClient.getInstance();
        if (mc == null || mc.player == null || mc.world == null) {
            return;
        }
        // Only the local bot player is relevant; ignore damage to other entities.
        if (packet.entityId() != mc.player.getId()) {
            return;
        }
        Entity attacker = mc.world.getEntityById(packet.sourceDirectId());
        if (!(attacker instanceof PlayerEntity)) {
            attacker = mc.world.getEntityById(packet.sourceCauseId());
        }
        if (attacker instanceof PlayerEntity player && player != mc.player) {
            AutoBattle.onHitByPlayer(player);
        }
    }
}
